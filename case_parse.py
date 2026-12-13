# -*- coding: utf-8 -*-
"""案例文本规则解析层：把维修对话记录解析为结构化线索，供 AI 草案抽取 grounding。

设计目标：
1. 零 LLM 成本、毫秒级、完全可测——报警码/设备/处置动词/恢复状态等强规则先抽出来；
2. 给大模型提供"可信候选"（grounding），显著降低编造与目标故障误判；
3. 报警码是工业现场最强证据：规则层匹配到已有故障时，可纠正 LLM 的误判（NEW → 并入已有故障）。
"""
import re

# 症状句式（用于从故障描述里拆出现象句）
SYMPTOM_PAT = re.compile(
    r"报警|报\s?[A-Z]{0,3}\d{2,4}|异响|不转|转不动|启动不了|无法启动|漏油|渗油|"
    r"温度[高偏]|压力[低不足]|气压不足|卡[住滞死]|失效|失灵|跳动|漂移|过热|发烫|排屑|不上电|跳机"
)
# 处置动词（从处置动作里拆出动作句）
ACTION_VERBS = ("更换", "清理", "紧固", "加注", "补充", "打磨", "复位", "清洗",
                "调整", "修复", "重插", "断电重启", "试机", "清除", "疏通", "校验")
# 已恢复正常
RECOVER_PAT = re.compile(r"试机正常|已恢复|恢复正常|运行正常|不再报|报警消除|故障消除|正常了")
# 单据/工单号（WO-20261127-001、K-20261126-231943 等），避免其中的数字段被误当报警码
DOC_ID_PAT = re.compile(r"[A-Z]{1,4}-\d{3,}(?:-\d{3,})?")
# 报警码：字母开头 2-4 位数字（X03/AL751）或 3-4 位纯数字（431/5067），按边界防子串误命中
CODE_PAT = re.compile(r"(?<![A-Za-z0-9])([A-Z]{1,3}\d{2,4}|\d{3,4})(?![A-Za-z0-9])")
DEFAULT_KNOWN_DEVICES = ("VMC850", "VMC650", "CK6140")
GENERIC_DEVICE_PAT = re.compile(
    r"(?<![A-Za-z0-9])(VMC|HMC|CK|TCK|CJK)-?\s?(\d{2,4}[A-Z]?)(?![A-Za-z0-9])",
    re.I,
)


def extract_device_model(
    text: str,
    known_devices: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, str, str]:
    """从文本中动态识别设备型号，返回 (规范化型号, 字母前缀, 数字段)。

    优先按图谱 meta.devices 配置动态匹配（兼容连字符/空格，如 CK-6140 / vmc 650 / CK6140-01），
    未命中配置时回退通用机床型号规则（VMC/HMC/CK/TCK/CJK），新增机型改配置即可零代码生效。
    """
    if not text:
        return "", "", ""
    s = str(text)
    candidates = list(known_devices or DEFAULT_KNOWN_DEVICES)
    for dev in candidates:
        clean = str(dev or "").strip()
        if not clean:
            continue
        m_dev = re.match(r"^([A-Za-z]+)[-_\s]*(\d+[A-Za-z0-9]*)$", clean)
        if m_dev:
            prefix, tail = m_dev.group(1), m_dev.group(2)
            pat = rf"(?<![A-Za-z0-9]){re.escape(prefix)}-?\s?{re.escape(tail)}(?![A-Za-z0-9])"
            if re.search(pat, s, re.I):
                return f"{prefix.upper()}{tail.upper()}", prefix.upper(), re.sub(r"\D", "", tail)
        elif re.search(rf"(?<![A-Za-z0-9]){re.escape(clean)}(?![A-Za-z0-9])", s, re.I):
            return clean.upper(), re.sub(r"[^A-Za-z]", "", clean).upper(), re.sub(r"\D", "", clean)

    m_gen = GENERIC_DEVICE_PAT.search(s)
    if m_gen:
        prefix = m_gen.group(1).upper()
        tail = m_gen.group(2).upper()
        return f"{prefix}{tail}", prefix, re.sub(r"\D", "", tail)
    return "", "", ""


def split_sentences(text: str) -> list[str]:
    """按中英文标点/换行切句。"""
    if not text:
        return []
    return [s.strip() for s in re.split(r"[。；;！!？?\n]", str(text)) if s.strip()]


def parse_case(record: dict, kg) -> dict:
    """解析一条维修记录，产出规则层线索。kg 为 FaultTree 实例（只读使用）。"""
    known_devs = ((getattr(kg, "data", None) or {}).get("meta") or {}).get("devices") or DEFAULT_KNOWN_DEVICES
    device_raw = str(record.get("device") or "")
    fault_text = str(record.get("fault") or "")
    dev_model, _, dev_digits = extract_device_model(device_raw, known_devs)
    if not dev_model:
        dev_model, _, dev_digits = extract_device_model(fault_text, known_devs)
    device = dev_model or (device_raw.strip() or "未指定设备")

    cause_text = str(record.get("root_cause") or "")
    action_text = str(record.get("action") or "")
    full_text = "；".join(x for x in (device_raw, fault_text, cause_text, action_text) if x)

    # 报警码：全文抽取（先剔除单据号，再排除设备型号本身），对照图谱标注哪些是"已知码"
    scan_text = DOC_ID_PAT.sub(" ", full_text)
    known_upper = {re.sub(r"[-_\s]", "", str(d)).upper() for d in known_devs if d}
    known_digits = {re.sub(r"\D", "", str(d)) for d in known_devs if len(re.sub(r"\D", "", str(d))) >= 3}
    codes = []
    for m2 in CODE_PAT.finditer(scan_text):
        c = m2.group(1).upper()
        if (
            c in known_upper
            or (dev_model and c == dev_model.upper())
            or (dev_digits and c == dev_digits)
            or c in known_digits
            or GENERIC_DEVICE_PAT.fullmatch(c)
        ):
            continue   # 设备型号（VMC850/850、CK6140/6140 等）不是报警码
        codes.append(c)
    codes = list(dict.fromkeys(codes))[:10]
    known_codes = {code: fid for fid, f in kg.faults.items() for code in f.get("alarm_codes", [])}
    code_hits = [{"code": c, "fault_id": known_codes[c]} for c in codes if c in known_codes]

    # 图谱匹配猜测（报警码优先，其次现象关键词——复用图谱自身匹配器；kg 为部分替身时容忍缺失）
    try:
        fault_guess = kg.match_fault(full_text)
    except Exception:  # noqa: BLE001
        fault_guess = None

    symptoms = [s for s in split_sentences(fault_text) if SYMPTOM_PAT.search(s)][:5] or \
               (split_sentences(fault_text)[:3] if fault_text else [])
    actions = [s for s in split_sentences(action_text)
               if any(v in s for v in ACTION_VERBS)][:6] or split_sentences(action_text)[:3]
    recovered = bool(RECOVER_PAT.search(full_text))

    # 备件命中：处置文本里出现图谱备件名（说明该案例可关联备件节点）
    parts_map = getattr(kg, "parts", None) or {}
    part_hits = [pid for pid, p in parts_map.items()
                 if p.get("name") and p["name"][:4] in full_text][:5]

    return {
        "device": device,
        "alarm_codes": codes,
        "code_hits": code_hits,
        "fault_guess": ({"id": fault_guess["id"], "name": fault_guess["name"]} if fault_guess else None),
        "symptoms": symptoms,
        "actions": actions,
        "recovered": recovered,
        "part_hits": part_hits,
        "case_text": f"设备{device}。故障：{fault_text or '未描述'}。根因：{cause_text or '未描述'}。处置：{action_text or '未描述'}",
    }


def summarize(parsed: dict) -> str:
    """解析结果一行摘要（前端/日志展示用）。"""
    if not parsed:
        return "未解析"
    guess = parsed.get("fault_guess")
    rec = "是" if parsed.get("recovered") else "否"
    return (
        f"设备 {parsed.get('device', '？')}｜报警码 {('、'.join(parsed.get('alarm_codes') or []) or '无')}"
        f"｜图谱匹配 {guess['name'] if guess else '无'}｜已恢复 {rec}｜动作 {len(parsed.get('actions') or [])} 条"
    )


def rule_tags(parsed: dict) -> list[str]:
    """由规则解析直接生成的入库标签（与 LLM 内容标签合并去重）。"""
    tags = ["现场回流"]
    if parsed.get("device") and parsed["device"] != "未指定设备":
        tags.append(parsed["device"])
    for hit in parsed.get("code_hits") or []:
        tags.append(f"报警码{hit['code']}")
    if parsed.get("recovered"):
        tags.append("已验证恢复")
    return tags


def maybe_correct_fault(draft: dict, parsed: dict) -> str | None:
    """规则纠偏：LLM 判 NEW 但规则层按报警码强匹配到了已有故障 → 改判并入。

    只在证据足够时纠偏：识别到的报警码里至少一个属于该图谱故障。
    返回纠偏后的 fault_id，无需纠偏返回 None。
    """
    if draft.get("fault_id") != "NEW":
        return None
    hits = parsed.get("code_hits") or []
    if hits:
        fid = hits[0]["fault_id"]
        draft["fault_id"] = fid
        draft.pop("fault_name", None)
        draft["corrected_by"] = f"规则解析按报警码 {hits[0]['code']} 纠偏并入 {fid}"
        return fid
    return None
