# -*- coding: utf-8 -*-
"""传感器仿真通道：模拟 PLC/传感器实时数据 + 阈值监控 + Agent 主动告警。

纯软件仿真，零硬件依赖。后台线程每 3 秒采样一次；
连续 2 次越限 → 生成告警事件（含面向工人的主动询问话术）；
连续 3 次恢复 → 事件自动关闭。
主动告警按浏览器会话投递（每个事件对每个会话只推一次），
支持故障注入测试（确定性触发异常，用于端到端回归与监控联调）。
"""
import json
import math
import os
import random
import re
import threading
from datetime import datetime
from pathlib import Path
from time import time

import plc_link as plc

DATA_DIR = Path(__file__).parent / "data"
EVENTS_FILE = DATA_DIR / "sensor_events.json"

# 指标定义：base 基线值 / normal 正常区间 / dir 自然异常方向 / hint 排查建议（与图谱故障对齐）/ ask 一键排查话术
METRICS = {
    "chuck_pressure": {"label": "卡盘压力", "unit": "bar", "base": 5.2, "normal": (4.5, 6.0), "dir": "low",
                       "hint": "夹持力可能不足，存在工件打滑风险。建议优先看气源压力表读数，再检查气源三联件是否堵塞",
                       "ask": "VMC850 卡盘压力偏低，帮我排查原因"},
    "spindle_temp": {"label": "主轴温度", "unit": "°C", "base": 42, "normal": (25, 65), "dir": "high",
                     "hint": "主轴温升偏快，可能与润滑不足或冷却异常有关，持续高温会触发过热报警",
                     "ask": "VMC850 主轴温度偏高，帮我排查原因"},
    "spindle_speed": {"label": "主轴转速", "unit": "rpm", "base": 3000, "normal": (2800, 3200), "dir": "low",
                      "hint": "实际转速低于设定值，可能与负载异常或传动打滑有关",
                      "ask": "VMC850 主轴转速上不去，帮我排查原因"},
    "lube_pressure": {"label": "润滑压力", "unit": "bar", "base": 2.2, "normal": (1.8, 2.6), "dir": "low",
                      "hint": "润滑单元压力不足，导轨/丝杠可能出现干摩擦，需要尽快处理",
                      "ask": "VMC650 润滑压力异常，帮我排查原因"},
    "cool_temp": {"label": "冷却液温度", "unit": "°C", "base": 24, "normal": (18, 35), "dir": "high",
                  "hint": "冷却液温度偏高，散热能力下降，长时间高负载加工可能影响加工精度",
                  "ask": "VMC650 冷却液温度偏高，帮我排查原因"},
}

DEVICES = {
    "VMC850": ["chuck_pressure", "spindle_temp", "spindle_speed"],
    "VMC650": ["lube_pressure", "cool_temp", "spindle_temp"],
    "CK6140": ["chuck_pressure", "lube_pressure", "spindle_temp"],
}

TICK = 3             # 采样周期（秒）
BREACH_TICKS = 2     # 连续越限次数 → 告警
RECOVER_TICKS = 3    # 连续恢复次数 → 自动关闭
EPISODE_LEN = (6, 14)  # 自然异常工况持续采样数

_lock = threading.Lock()
_started = False
_persist = True
_allow_random = True
_readings = {dev: {} for dev in DEVICES}
_breach = {}
_recover = {}
_episode = {}
_events = []
_delivered = {}  # sid -> 已推送事件 id 集合


def _normal_value(meta):
    return meta["base"] * (1 + 0.03 * math.sin(time() / 37 + hash(meta["label"]) % 6) + random.uniform(-0.02, 0.02))


def _abnormal_value(meta, kind):
    lo, hi = meta["normal"]
    if kind == "low":
        return random.uniform(lo * 0.55, lo * 0.78)
    return random.uniform(hi * 1.15, hi * 1.4)


def _raise_event(dev, mk, value, kind):
    if any(e["device"] == dev and e["metric"] == mk and e["status"] == "active" for e in _events):
        return
    meta = METRICS[mk]
    lo, hi = meta["normal"]
    cmp_word = "偏低" if kind == "low" else "偏高"
    _events.insert(0, {
        "id": f"AL-{datetime.now().strftime('%H%M%S')}-{dev}-{mk[:4]}",
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": dev, "metric": mk, "metric_label": meta["label"],
        "value": round(value, 1), "unit": meta["unit"], "kind": kind, "compare": cmp_word,
        "normal": [lo, hi], "status": "active",
        "hint": meta["hint"],
        "question": (f"我持续监测 {dev} 的传感器数据，发现 {meta['label']}明显{cmp_word}"
                     f"（当前 {round(value, 1)} {meta['unit']}，正常 {lo}–{hi} {meta['unit']}）。"
                     f"{meta['hint']}。需要我带你一步步排查吗？"),
        "ask": re.sub(r"^[A-Za-z0-9-]+(?=\s)", dev, meta["ask"]),
    })
    del _events[50:]
    _save_events()


def _tick(overrides=None):
    """采样一次。overrides: {(device, metric): value} 供测试注入确定性读数。

    数据链路：仿真物理产生原始值 → 写入 Modbus 保持寄存器 → 经标准 Modbus TCP
    读回 → 阈值监控/事件引擎（外部 PLC 模式下第 2、3 步读的是真实寄存器）。
    协议读取失败时自动用仿真值兜底，演示永不中断。
    """
    overrides = overrides or {}
    now = datetime.now().strftime("%H:%M:%S")
    # 1) 生成原始读数（自然波动 or 异常工况），测试注入值优先
    raw = {}
    for dev, metrics in DEVICES.items():
        for mk in metrics:
            meta = METRICS[mk]
            key = (dev, mk)
            ep = _episode.get(key)
            if ep and ep["left"] > 0:
                ep["left"] -= 1
                value = _abnormal_value(meta, ep["kind"])
            else:
                if ep:
                    _episode.pop(key, None)
                elif _allow_random and random.random() < 0.003:  # 自然偶发异常工况（约 10 分钟一次）
                    _episode[key] = {"left": random.randint(*EPISODE_LEN), "kind": meta["dir"]}
                    _episode[key]["left"] -= 1
                value = _normal_value(meta)
            raw[key] = overrides.get(key, value)
    # 2) 协议回路：写寄存器 → Modbus TCP 读回（失败兜底用仿真值）
    plc.push_values(raw)
    final = plc.read_all() or raw
    # 3) 阈值判定 → 告警事件 → 读数落盘
    for dev, metrics in DEVICES.items():
        for mk in metrics:
            meta = METRICS[mk]
            key = (dev, mk)
            value = final.get(key, raw[key])
            ok = meta["normal"][0] <= value <= meta["normal"][1]
            _readings[dev][mk] = {"label": meta["label"], "v": round(value, 1), "unit": meta["unit"], "ok": ok, "t": now}
            if not ok:
                _breach[key] = _breach.get(key, 0) + 1
                _recover[key] = 0
                if _breach[key] == BREACH_TICKS:
                    kind = _episode[key]["kind"] if _episode.get(key) else meta["dir"]
                    _raise_event(dev, mk, value, kind)
            else:
                _recover[key] = _recover.get(key, 0) + 1
                _breach[key] = 0
                if _recover[key] == RECOVER_TICKS:
                    for ev in _events:
                        if ev["device"] == dev and ev["metric"] == mk and ev["status"] == "active":
                            ev["status"] = "resolved"
                            ev["resolved_at"] = now
                    _save_events()


def _load_events():
    global _events
    try:
        if EVENTS_FILE.exists():
            _events = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
            for ev in _events:  # 重启后旧 active 事件标记关闭（采样状态已丢失）
                if ev.get("status") == "active":
                    ev["status"] = "resolved"
                    ev["resolved_at"] = "服务重启"
    except Exception:  # noqa: BLE001
        _events = []


def _save_events():
    if not _persist:
        return
    try:
        EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        EVENTS_FILE.write_text(json.dumps(_events[:50], ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _loop():
    while True:
        with _lock:
            try:
                _tick()
            except Exception:  # noqa: BLE001
                pass
        threading.Event().wait(TICK)


def ensure_started():
    """启动仿真线程与 Modbus 协议层（幂等）。"""
    global _started
    with _lock:
        if _started:
            return
        _started = True
        _load_events()
    threading.Thread(target=_loop, daemon=True, name="sensor-sim").start()
    if not os.environ.get("MAINT_MODBUS_DISABLE"):
        plc.setup(DEVICES, METRICS)
        plc.ensure_started()


def readings():
    with _lock:
        return {dev: {mk: dict(v) for mk, v in ch.items()} for dev, ch in _readings.items()}


def events(limit=20):
    with _lock:
        return [dict(e) for e in _events[:limit]]


def inject(device, metric=None):
    """演示注入：强制进入异常工况（约 6~9 秒后触发告警）。"""
    if device not in DEVICES:
        return {"ok": False, "error": f"未知设备 {device}"}
    mk = metric if metric in DEVICES[device] else DEVICES[device][0]
    with _lock:
        _episode[(device, mk)] = {"left": random.randint(8, 12), "kind": METRICS[mk]["dir"]}
        _breach[(device, mk)] = 0
    return {"ok": True, "device": device, "metric": mk, "label": METRICS[mk]["label"],
            "message": f"已注入 {device} {METRICS[mk]['label']}异常工况，约 6~9 秒后触发告警"}


def undelivered_for(sid):
    """取该会话未收到过的主动告警。

    新访客语义：会话首次轮询时，把"会话开始之前就已存在"的活跃告警标记为已读——
    保证每个新访客进来都是干净界面，只有会话开启之后新触发的告警才会推送。
    """
    with _lock:
        key = str(sid)[-8:]
        entry = _delivered.get(key)
        if entry is None:
            entry = {"seen": {e["id"] for e in _events if e["status"] == "active"}}
            _delivered[key] = entry
        seen = entry["seen"]
        out = [dict(e) for e in _events if e["status"] == "active" and e["id"] not in seen]
        for e in out:
            seen.add(e["id"])
        if len(_delivered) > 60:  # 防膨胀
            _delivered.pop(next(iter(_delivered)))
        return out


def reset_for_test():
    """测试用：清空状态并关闭持久化与协议层（同时关闭随机偶发波动以保证单测确定性）。"""
    global _started, _persist, _allow_random, _readings
    with _lock:
        _started = True  # 阻止 ensure_started 起线程
        _persist = False
        _allow_random = False
        _readings = {dev: {} for dev in DEVICES}
        _breach.clear()
        _recover.clear()
        _episode.clear()
        _events.clear()
        _delivered.clear()
    plc.reset_for_test()
