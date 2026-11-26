# -*- coding: utf-8 -*-
"""近似码校验算法（vision.code_hints）离线评测脚本。

用线上实拍误读案例 + 易混字符构造用例，对确定性的码表核对算法跑评测，
产出可复现指标报告（data/code_check_benchmark_result.json）。

指标口径：
- 用例：(识别码, 真值码, 期望提示类型)
- 码表覆盖率：真值在本厂报警码表内的用例占比（码表扩充属内容工作，本脚本如实统计）
- 近似提示命中率：期望 near/confusion 的用例中，提示点名正确码表码的比例
- 易混位提示召回：码表外且含易混字符的码，提示点名易混位的比例
- 误提示率：码表内精确码被提示的比例（安全红线，必须为 0）
"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import vision

REPORT_PATH = Path(__file__).parent / "data" / "code_check_benchmark_result.json"

# (识别码, 真值码, 期望提示类型, 来源)
# 期望类型：exact(码表内，不得提示) / near / confusion / unknown_confusion / unknown_plain
CASES = [
    # —— 线上实拍误读案例（2026-11-26 实拍，字符级误读）——
    ("4B1", "431", "near", "实拍：3 误读为 B"),
    ("5O6", "506", "near", "实拍：0 误读为 O"),
    ("7S1", "751", "near", "实拍：5 误读为 S"),
    ("SP9043", "SP4043", "unknown_confusion", "实拍：0 误读为 9（FANUC 屏）"),
    ("DS9010", "DS0610", "unknown_confusion", "实拍：0 误读为 9（FANUC 屏）"),
    # —— FANUC 码读对但不在本厂码表内 ——
    ("SP4043", "SP4043", "unknown_confusion", "实拍：读对但码表外"),
    ("EX1049", "EX1049", "unknown_confusion", "实拍：读对但码表外"),
    ("DS0610", "DS0610", "unknown_confusion", "实拍：读对但码表外"),
    ("SM9443", "SM9443", "unknown_confusion", "合成：含 9（与 0 易混）"),
    # —— 合成：多位易混（距离 2，全部为易混对）——
    ("SO6", "506", "confusion", "合成：S→5 且 O→0"),
    ("4B7", "431", "confusion", "合成：B→3 且 7→1"),
    # —— 码表内精确码（误提示红线）——
    ("X03", "X03", "exact", "码表内"),
    ("431", "431", "exact", "码表内"),
    ("506", "506", "exact", "码表内"),
    ("507", "507", "exact", "码表内"),
    ("751", "751", "exact", "码表内"),
    ("752", "752", "exact", "码表内"),
    # —— 码表外且无易混字符 ——
    ("TY", "TY", "unknown_plain", "合成：无易混字符"),
    # —— 长度差异（漏读一位）——
    ("X0", "X03", "near", "合成：漏读一位"),
]


def classify(hints: list[str]) -> str:
    if not hints:
        return "exact"
    hint = hints[0]
    if "只差一个字符" in hint:
        return "near"
    if "高度相似" in hint:
        return "confusion"
    if "易混" in hint:
        return "unknown_confusion"
    return "unknown_plain"


def run() -> dict:
    table = vision.alarm_code_table()
    rows = []
    for read, true, expect, source in CASES:
        hints = vision.code_hints([read])
        got = classify(hints)
        ok = got == expect
        if expect in ("near", "confusion"):
            ok = got == expect and any(true in hint for hint in hints)
        rows.append({
            "read": read, "true": true, "expect": expect, "got": got,
            "ok": ok, "source": source, "hints": hints,
        })

    total = len(rows)
    exact_cases = [r for r in rows if r["expect"] == "exact"]
    false_hints = [r for r in exact_cases if r["got"] != "exact"]
    near_cases = [r for r in rows if r["expect"] in ("near", "confusion")]
    near_hit = [r for r in near_cases if r["ok"]]
    unknown_conf = [r for r in rows if r["expect"] == "unknown_confusion"]
    conf_hit = [r for r in unknown_conf if r["ok"]]
    table_true = [r for r in rows if r["true"] in table]

    metrics = {
        "cases": total,
        "table_coverage": round(len(table_true) / total, 3),
        "near_hit_rate": round(len(near_hit) / len(near_cases), 3) if near_cases else None,
        "confusion_note_recall": round(len(conf_hit) / len(unknown_conf), 3) if unknown_conf else None,
        "false_hint_count": len(false_hints),
        "ok_rate": round(sum(1 for r in rows if r["ok"]) / total, 3),
    }
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "code_table": sorted(table),
        "metrics": metrics,
        "cases": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"报告已写入 {REPORT_PATH}")
    if false_hints:
        print("!! 误提示红线被触发：", [r["read"] for r in false_hints])
        sys.exit(1)
    return report


if __name__ == "__main__":
    run()
