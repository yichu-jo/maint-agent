# -*- coding: utf-8 -*-
"""故障树知识图谱：加载与查询推理。

实体：故障(F) - 诱因(C) - 备件(P)，通过 fault -> causes -> parts 链路组织。
核心能力：按报警码/现象匹配故障，按"由简到繁"排序诱因（先低成本低风险，
          再按先验概率），沿链路取备件信息。
"""
import copy
import json
import os
import re
import threading
from pathlib import Path

KG_PATH = Path(__file__).parent / "fault_tree.json"
_KG_WRITE_LOCK = threading.Lock()

# 排序权重：成本越低越先查（安全铁律：不因概率高就让人先拆主轴），同档内按后验概率降序
_COST_ORDER = {"低": 0, "中": 1, "高": 2}

# ---------- 贝叶斯排查策略自学习 ----------
# 每个诱因的"是否为真实根因"看作伯努利试验，用 Beta 分布作共轭先验：
#   先验由人工标注的 prob 映射而来，PRIOR_STRENGTH 表示该先验相当于多少条历史案例的证据量；
#   每次维修回流确认真实根因即观测一次（one-vs-rest：命中的记 1 次成功，同故障其余诱因
#   各记 MISS_WEIGHT 次失败）。后验均值 = (α₀+hits) / (α₀+hits + β₀+misses)。
# 失败记折扣权重，因为历史台账里的"没查到"受排查顺序影响，属弱反证。
PRIOR_STRENGTH = 4.0
MISS_WEIGHT = 0.5


class FaultTree:
    def __init__(self, path: Path = KG_PATH):
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.faults = self.data["faults"]
        self.causes = self.data["causes"]
        self.parts = self.data["parts"]

    # ---------- 故障匹配 ----------

    def match_fault(self, text: str) -> dict | None:
        """根据报警码或故障关键词匹配故障节点。

        优先匹配报警码（强证据），其次按名称/现象关键词包含匹配。
        ASCII 报警码按独立边界匹配（431 不命中 4312、751 不命中 A751B），
        中文关键词保持包含匹配，大小写不敏感。
        """
        text = text or ""
        # 1) ASCII 报警码匹配：强证据，按词边界精确短路（431 不命中 4312、751 不命中 A751B）
        for fid, fault in self.faults.items():
            for code in fault["alarm_codes"]:
                if not code.isascii():
                    continue  # 中文"现象码"（异响/卡盘等）走第 2 步证据计权，避免单词短路误判
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", text, re.I):
                    return {"id": fid, **fault}

        # 2) 名称/现象关键词匹配（粗词完整命中 + 字符二元组去重命中 + 中文现象码强证据 +
        #    同义词扩展，合计达到阈值才判匹配：既容忍口语化描述，又避免单个词抢占多证据结果）
        text_ext = _expand_synonyms(text)   # 口语别名 → 手册规范词
        best, best_hits = None, 0
        for fid, fault in self.faults.items():
            kws = (fault["name"], fault["phenomenon"])
            full = sum(1 for kw in kws for w in _split_keywords(kw) if w and w in text_ext)
            grams = sum(1 for kw in kws
                        for bg in dict.fromkeys(_bigrams(_strip_generic(kw))) if bg in text_ext)  # kw 内去重 + 剔除通用词
            codes = sum(3 for code in fault["alarm_codes"]
                        if not code.isascii() and code in text)  # 中文现象码 = 强证据
            hits = full + grams + codes
            if hits > best_hits:
                best, best_hits = {"id": fid, **fault}, hits
        return best if best_hits >= 3 else None

    def get_fault(self, fault_id: str) -> dict | None:
        fault = self.faults.get(fault_id)
        return {"id": fault_id, **fault} if fault else None

    # ---------- 推理 ----------

    def ranked_causes(self, fault_id: str) -> list[dict]:
        """返回按"由简到繁 + 贝叶斯自适应"排序的诱因清单。

        主序保留成本分档（低→中→高，工业安全铁律），档内按后验概率降序——
        后验随每次维修回流更新，因此同一故障的排查顺序会随真实数据演化。
        """
        fault = self.faults.get(fault_id)
        if not fault:
            return []
        items = []
        for rank, cid in enumerate(fault["causes"], 1):
            cause = self.causes[cid]
            alpha, beta = _beta_params(cause)
            stats = cause.get("stats") or {}
            items.append(
                {
                    "id": cid,
                    "name": cause["name"],
                    "prob": round(alpha / (alpha + beta), 3),   # 后验（用于排序与展示）
                    "prior": cause["prob"],                      # 人工标注先验
                    "hits": round(float(stats.get("hits", 0)), 2),
                    "misses": round(float(stats.get("misses", 0)), 2),
                    "learned": float(stats.get("hits", 0)) > 0,   # 是否已被真实数据修正过
                    "cost": cause["cost"],
                    "risk": cause["risk"],
                    "check_steps": cause["check_steps"],
                    "risk_note": cause.get("risk_note", ""),
                    "parts": cause["parts"],
                }
            )
        items.sort(key=lambda c: (_COST_ORDER.get(c["cost"], 9), -c["prob"]))
        for rank, item in enumerate(items, 1):
            item["rank"] = rank
        return items

    # ---------- 贝叶斯排查策略自学习 ----------

    def observe_outcome(self, fault_id: str, cause_id: str, record_id: str = "") -> bool:
        """记录一次"确认真实根因"的维修结果，更新该故障下所有候选诱因的贝叶斯统计。

        one-vs-rest 口径：命中诱因记 1 次成功；同故障其余诱因各记 MISS_WEIGHT 次失败。
        内存操作，需显式 save()。返回是否记录成功。
        """
        fault = self.faults.get(fault_id)
        if not fault or cause_id not in fault.get("causes", []):
            return False
        for cid in fault["causes"]:
            cause = self.causes[cid]
            stats = cause.setdefault("stats", {})
            if cid == cause_id:
                stats["hits"] = round(float(stats.get("hits", 0)) + 1.0, 2)
                if record_id:
                    stats["last_hit"] = record_id
            else:
                stats["misses"] = round(float(stats.get("misses", 0)) + MISS_WEIGHT, 2)
        return True

    def ranking_delta(self, fault_id: str) -> list[dict]:
        """对比"纯先验排序"与"当前后验排序"，用于展示学习把哪些诱因的位置改变了。"""
        fault = self.faults.get(fault_id)
        if not fault:
            return []
        rows = []
        for cid in fault["causes"]:
            cause = self.causes[cid]
            alpha, beta = _beta_params(cause)
            rows.append({
                "id": cid,
                "name": cause["name"],
                "cost": cause["cost"],
                "prior": cause["prob"],
                "posterior": round(alpha / (alpha + beta), 3),
                "rank_prior": 0,
                "rank_now": 0,
            })
        by_prior = sorted(rows, key=lambda r: (_COST_ORDER.get(r["cost"], 9), -r["prior"]))
        by_now = sorted(rows, key=lambda r: (_COST_ORDER.get(r["cost"], 9), -r["posterior"]))
        for i, r in enumerate(by_prior, 1):
            r["rank_prior"] = i
        for i, r in enumerate(by_now, 1):
            r["rank_now"] = i
        for r in rows:
            r["delta"] = r["rank_prior"] - r["rank_now"]   # 正数=上升
        return by_now

    def reset_stats(self, fault_id: str | None = None) -> int:
        """清空学习统计（重置后验观测计数），返回清空的诱因数量。"""
        n = 0
        targets = [fault_id] if fault_id else list(self.faults.keys())
        for fid in targets:
            for cid in self.faults.get(fid, {}).get("causes", []):
                if self.causes[cid].pop("stats", None) is not None:
                    n += 1
        return n

    def get_part(self, part_id: str) -> dict | None:
        part = self.parts.get(part_id)
        return {"id": part_id, **part} if part else None

    # ---------- 知识回流：维修案例并入图谱 ----------

    def find_cause_by_name(self, fault_id: str, name: str) -> str | None:
        """在指定故障下按名称查诱因，用于审核合并时去重。"""
        for cid in self.faults[fault_id]["causes"]:
            if self.causes[cid]["name"] == name:
                return cid
        return None

    def add_cause(self, fault_id: str, name: str, check_steps: list[str],
                  cost: str = "中", risk: str = "中", prob: float = 0.10,
                  parts: list[str] | None = None, source: str = "") -> str:
        """把审核通过的维修案例沉淀为新诱因节点（内存操作，需显式 save）。

        同名诱因已存在时不重复创建，直接返回已有诱因 ID。
        """
        if fault_id not in self.faults:
            raise KeyError(f"图谱中不存在故障 {fault_id}")
        existing = self.find_cause_by_name(fault_id, name)
        if existing:
            return existing
        cid = next_seq_id("C_REFLOW_", self.causes.keys())
        cause = {
            "name": name,
            "prob": prob,
            "cost": cost,
            "risk": risk,
            "check_steps": check_steps,
            "parts": parts or [],
        }
        if source:
            cause["risk_note"] = f"来源：现场维修回流案例（{source}），经人工审核并入"
        self.causes[cid] = cause
        self.faults[fault_id]["causes"].append(cid)
        return cid

    def add_fault(self, fault_id: str, name: str, device: str,
                  alarm_codes: list[str] | None = None, phenomenon: str = "",
                  severity: str = "中", risk_note: str = "", source: str = "") -> str:
        """新增故障节点（知识回流 AI 预审核用；内存操作，需显式 save）。已存在时直接返回原 ID。"""
        if fault_id in self.faults:
            return fault_id
        if source:
            risk_note = (risk_note + "；" if risk_note else "") + f"来源：知识回流案例（{source}），经人工审核并入"
        self.faults[fault_id] = {
            "name": name,
            "device": device,
            "alarm_codes": alarm_codes or [],
            "phenomenon": phenomenon,
            "severity": severity,
            "risk_note": risk_note,
            "causes": [],
        }
        return fault_id

    def _atomic_write(self, target: Path):
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)

    def _snapshot_disk_before_write(self, target: Path, action: str):
        try:
            import store  # noqa: PLC0415 - 延迟导入避免潜在循环依赖
            if target.exists():
                disk_data = json.loads(target.read_text(encoding="utf-8"))
                old_ver = disk_data.get("meta", {}).get("version", "1.0")
                store.save_kg_snapshot(old_ver, disk_data, action=action or f"变更前快照 v{old_ver}")
            else:
                old_ver = self.data.get("meta", {}).get("version", "1.0")
                store.save_kg_snapshot(old_ver, copy.deepcopy(self.data), action=action or f"变更前快照 v{old_ver}")
        except Exception:  # noqa: BLE001 - 快照失败不阻断保存主流程
            pass

    def save(self, path: Path | None = None, action: str = "", snapshot: bool = True):
        """原子写回图谱文件，版本号自动 +0.1；正式保存时先留存旧版快照以支持回滚。"""
        target = path or KG_PATH
        with _KG_WRITE_LOCK:
            if snapshot and path is None:
                self._snapshot_disk_before_write(target, action)
            ver = self.data["meta"].get("version", "1.0")
            major, minor = ver.split(".")
            self.data["meta"]["version"] = f"{major}.{int(minor) + 1}"
            self._atomic_write(target)

    def rollback(self, target_version: str, path: Path | None = None) -> str:
        """回滚到指定快照版本（不可逆保护：回滚前也会先为当前状态留快照），返回新版本号。"""
        import store  # noqa: PLC0415
        snap = store.get_kg_snapshot(target_version)
        if not snap:
            raise KeyError(f"未找到版本 {target_version} 的快照")
        target = path or KG_PATH
        with _KG_WRITE_LOCK:
            self._snapshot_disk_before_write(target, f"回滚至 v{target_version} 前快照")
            cur_ver = self.data.get("meta", {}).get("version", "1.0")
            major, minor = cur_ver.split(".")
            new_ver = f"{major}.{int(minor) + 1}"
            restored = copy.deepcopy(snap)
            meta = restored.setdefault("meta", {})
            meta["version"] = new_ver
            meta["rolled_back_from"] = str(target_version)
            self.data = restored
            self.faults = self.data["faults"]
            self.causes = self.data["causes"]
            self.parts = self.data["parts"]
            self._atomic_write(target)
        return new_ver

    def reload(self, path: Path | None = None):
        """从磁盘重新加载（kg_review 审核并入后调用，保证所有会话立即可见新知识）。"""
        path = path or KG_PATH
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.faults = self.data["faults"]
        self.causes = self.data["causes"]
        self.parts = self.data["parts"]

    def list_faults(self) -> list[dict]:
        return [
            {"id": fid, "name": f["name"], "alarm_codes": f["alarm_codes"]}
            for fid, f in self.faults.items()
        ]


def next_seq_id(prefix: str, existing, width: int = 3) -> str:
    """基于现有 ID 集合生成不碰撞的递增流水号（防中间条目删除后长度计数覆写已有节点）。"""
    seen = set(existing)
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    max_n = 0
    for key in seen:
        m = pat.match(str(key))
        if m:
            max_n = max(max_n, int(m.group(1)))
    n = max_n + 1
    while f"{prefix}{n:0{width}d}" in seen:
        n += 1
    return f"{prefix}{n:0{width}d}"


def _beta_params(cause: dict) -> tuple[float, float]:
    """把人工先验 prob 映射为 Beta(α, β)，再叠加累计观测得到后验参数。

    α = prob × n₀ + hits，β = (1 - prob) × n₀ + misses。
    先验概率先钳到 [0.01, 0.95]，避免 prob=0 时 Beta 退化成无法学习的状态。
    """
    prior = float(cause.get("prob", 0.1) or 0.0)
    prior = min(max(prior, 0.01), 0.95)
    stats = cause.get("stats") or {}
    alpha = prior * PRIOR_STRENGTH + float(stats.get("hits", 0))
    beta = (1 - prior) * PRIOR_STRENGTH + float(stats.get("misses", 0))
    return alpha, beta


def _split_keywords(text: str) -> list[str]:
    """把故障名称/现象切成粗粒度关键词，用于包含匹配。"""
    separators = ("、", "/", "，", ",", "或", "与", " ")
    for sep in separators:
        text = text.replace(sep, "|")
    return [w for w in text.split("|") if len(w) >= 2]


def _bigrams(text: str) -> list[str]:
    """中文名称/现象的字符二元组，容忍口语化描述中的插入语。"""
    cleaned = [c for c in text if c not in "、/，,。或与 "]
    return ["".join(cleaned[i:i + 2]) for i in range(len(cleaned) - 1)]


# 无故障区分度的通用词：出现在几乎所有故障描述里，参与二元组计分会造成
# "模块报警""单元异常"这类泛词组合误命中，匹配前先剔除
_GENERIC_WORDS = ("报警", "异常", "故障", "单元")


def _strip_generic(text: str) -> str:
    for w in _GENERIC_WORDS:
        text = text.replace(w, "")
    return text


# 领域同义词典：车间口语 → 手册用语（依据维修手册与口语习惯整理）。
# 匹配时把命中的别名的规范词拼进匹配文本，让"孔径变大"也能命中"尺寸漂移"。
_SYNONYM_GROUPS = (
    ("尺寸", ("孔径", "外径", "轮廓度", "椭圆度", "锥度")),
    ("漂移", ("变大", "偏大", "越加工越大", "漂大")),
    ("异响", ("噪声", "吱吱响", "闷响", "吱吱叫")),
    ("过热", ("烫手", "发热", "温升")),
    ("卡滞", ("转不动", "不转", "卡死", "卡住")),
    ("渗漏", ("漏液", "漏水", "渗油", "渗水")),
    ("不足", ("没劲", "无力", "上不去", "不够")),
    ("变质", ("发臭", "异味", "变味", "发黑")),
    ("堵塞", ("堵死", "堵住", "堵塞")),
)


def _expand_synonyms(text: str) -> str:
    extras = [canonical for canonical, aliases in _SYNONYM_GROUPS
              if any(a in text for a in aliases)]
    return text + " " + " ".join(extras) if extras else text
