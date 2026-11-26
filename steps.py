# -*- coding: utf-8 -*-
"""从智能体回复中提取"当前检修步骤"，供语音播报使用。

智能体的回复是自由文本（背景说明 + 风险提醒 + 当前这一步 + 分支条件），
直接整段朗读既冗长又容易漏掉安全提醒。这里把回复拆段，定位出"当前这一步"，
并把断电/验电之类的风险提醒单独拎出来放在最前面播报。
"""
import re

# 安全风险词：命中即视为风险提醒段
_RISK_WORDS = ("断电", "验电", "带电", "挂牌", "危险", "高危", "注意安全",
               "误操作", "触电", "别反复上电")

# 步骤标记：第 1 步 / 第一步 / 步骤1 / 先做第一步
_STEP_PATTERNS = (
    re.compile(r"第\s*[0-9一二三四五六七八九十]+\s*步"),
    re.compile(r"先做第?[一二三四五六七八九十0-9]*步"),
    re.compile(r"步骤\s*[0-9一二三四五六七八九十]"),
)

# 动作词：强动作词基本可判定为"要动手做的事"，弱动作词只作辅助
_ACTION_WORDS = ("检查", "确认", "查看", "测量", "复位", "紧固", "更换", "记录下",
                 "拍照", "反馈", "告诉我", "试机", "清理", "打开", "取下", "拧紧",
                 "打磨", "拔插", "断开", "挂牌", "验电", "补加", "看")
_WEAK_ACTION_WORDS = ("请", "先", "动", "试")


def _flatten(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _clean(text: str) -> str:
    """去掉 Markdown 记号与 emoji 残留，把提示符转成口语词，便于朗读。"""
    text = re.sub(r"\*\*([^*]*)\*\*", r"\1", text)
    text = re.sub(r"[*`#]+", "", text)
    text = text.replace("⚠️", "注意，").replace("⚠", "注意，")
    text = re.sub(r"[️‍\U0001F300-\U0001FAFF\U00002600-\U000027BF]", "", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*[-*•>\s]\s*", "", line).strip()
        line = re.sub(r"^\d+[.、)）]\s+", "", line).strip()
        line = line.rstrip("：:").strip()
        if not line or not re.search(r"[\w\u4e00-\u9fff]", line):
            continue  # 只剩标点的碎行不播报
        lines.append(line.rstrip("；;，,、").strip())
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith(("。", "！", "？", ".")):
            out += line
        else:
            out += "；" + line
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"(注意，)\s+", r"\1", out)
    out = re.sub(r"[（(【\[、，,：:\s；]+$", "", out)
    return out


def _is_step_heading(block: str) -> bool:
    """标题式步骤段：整段基本就是"第 N 步"这类小标题，动作正文在下一段。

    智能体新格式会写成 "### 第一步（现在只做这一步）" + 空行 + 正文，
    标题本身没有动作词，必须单独识别，否则整条步骤会被漏掉。
    """
    text = re.sub(r"^[#>*~\s]+", "", block or "").strip()
    if not text or len(text) > 40:
        return False
    for pattern in _STEP_PATTERNS:
        match = pattern.search(text)
        if match and match.start() <= 2:
            return True
    return False


def _has_action(text: str) -> bool:
    return any(word in text for word in _ACTION_WORDS + _WEAK_ACTION_WORDS)


def _is_step_block(block: str) -> bool:
    """段落是否就是"当前这一步"。

    要求步骤标记出现在段首附近，且标记后面跟着真正的动作内容；
    这样"咱们按由简到繁来，先做第一步："这类引导句不会被误判成步骤。
    """
    flat = _flatten(block)
    if len(flat) < 6:
        return False
    for pattern in _STEP_PATTERNS:
        match = pattern.search(flat)
        if not match:
            continue
        if match.start() > 40:
            continue
        tail = flat[match.end():].strip(" ：:，,。.、—-")
        if len(tail) >= 4 and _has_action(tail):
            return True
    return False


def _has_risk(block: str) -> bool:
    return any(word in block for word in _RISK_WORDS)


def _continuation_only(block: str) -> bool:
    """整段是否只由分支条件构成（如果… / （1）… / 1. …）。"""
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if not lines:
        return False
    for line in lines:
        item = re.sub(r"^[-*•]\s*", "", line)
        if item[:1] in "（(":
            continue
        if re.match(r"^[0-9一二三四五六七八九十]+\s*[.、)）]", item):
            continue
        if item.startswith(("如果", "要是", "若")):
            continue
        return False
    return True


def _is_note_block(block: str) -> bool:
    """引用块形式的补充说明（如"> 注意：…"），属于步骤的附加信息。"""
    stripped = (block or "").lstrip()
    return stripped.startswith(">")


def _is_list_block(block: str) -> bool:
    """清单段：如"具体看两点：" + 编号条目，属于步骤的展开内容。"""
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if not lines:
        return False
    items = 0
    for line in lines:
        item = re.sub(r"^[-*•>\s]\s*", "", line)
        if re.match(r"^[0-9一二三四五六七八九十]+\s*[.、)）]", item) or item[:1] in "（(":
            items += 1
            continue
        if items == 0 and item.endswith(("：", ":")):
            continue  # 引导句，如"具体看两点："
        return False
    return items > 0


def _collect_step(blocks: list[str], index: int, heading: bool = False) -> list[int]:
    """步骤正文下标：步骤段 + 其后的分支条件、清单、补充说明；
    标题式步骤还要带上紧随的动作正文段。"""
    parts = [index]
    take_body = heading or len(_clean(blocks[index])) <= 30
    body_taken = False
    cursor = index + 1
    while cursor < len(blocks):
        block = blocks[cursor]
        if _continuation_only(block) or _is_list_block(block) or _is_note_block(block):
            parts.append(cursor)
            cursor += 1
            continue
        if take_body and not body_taken:
            parts.append(cursor)
            body_taken = True
            cursor += 1
            continue
        break
    return parts


def _fallback_block(blocks: list[str], skip: set[int] | None = None) -> str:
    """没有明确步骤标记时，挑动作含量最高的一段（跳过"先做第一步："这类引导句）。"""
    skip = skip or set()
    usable = [b for i, b in enumerate(blocks)
              if i not in skip
              and not _is_note_block(b)
              and not any(p.search(_flatten(b)) for p in _STEP_PATTERNS)]
    if not usable:
        usable = blocks
    best, best_score = usable[0], 0
    for block in usable:
        score = sum(2 for word in _ACTION_WORDS if word in block)
        score += sum(1 for word in _WEAK_ACTION_WORDS if word in block)
        if len(_flatten(block)) > 120:
            score -= 2  # 长段落多为背景介绍，扣分
        if score > best_score:
            best, best_score = block, score
    return best


def _find_step(blocks: list[str]) -> tuple[int, bool]:
    """定位当前步骤段。返回 (段下标, 是否标题式)。

    两种写法都要认：
    - "第 1 步：断电、验电…" 这类步骤与动作同段；
    - "### 第一步（现在只做这一步）" 标题独占一段、正文另起一段。
    """
    for index, block in enumerate(blocks):
        if _is_step_block(block):
            return index, False
    for index, block in enumerate(blocks):
        if not _is_step_heading(block):
            continue
        if index + 1 >= len(blocks):
            continue
        nxt = blocks[index + 1]
        if _has_action(nxt) or _is_list_block(nxt):
            return index, True
    return -1, False


def extract_current_step(reply: str) -> dict:
    """返回当前检修步骤的播报文本。

    {"text": 播报文本, "has_step": 是否定位到明确步骤, "warning": 风险提醒}
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", reply or "") if b.strip()]
    if not blocks:
        return {"text": "", "has_step": False, "warning": ""}

    step_index, heading = _find_step(blocks)
    step_parts = _collect_step(blocks, step_index, heading) if step_index >= 0 else []
    step_set = set(step_parts)

    warning = ""
    for index, block in enumerate(blocks):
        if index in step_set:
            continue
        if _has_risk(block):
            warning = _clean(block)
            break

    if step_index < 0:
        spoken = _clean(_fallback_block(blocks, step_set))
        has_step = False
    else:
        spoken = _clean("\n".join(blocks[i] for i in step_parts))
        has_step = True

    if warning:
        spoken = f"{warning} {spoken}".strip()
    if len(spoken) > 400:
        spoken = spoken[:400].rstrip("；，, ") + "。"
    return {"text": spoken, "has_step": has_step, "warning": warning}


_NO_RISK = ("无", "暂无", "没有", "无风险")


def build_step(reply: str, structured: dict | None = None) -> dict:
    """优先用智能体登记的结构化步骤；没登记时回退到从回复文本提取。"""
    fallback = extract_current_step(reply)
    if not isinstance(structured, dict):
        return fallback
    current = _clean(structured.get("current_step") or "")
    if not current:
        return fallback
    risk = _clean(structured.get("risk_reminder") or "")
    if risk in _NO_RISK:
        risk = ""
    # 模型说"无风险"但回复里有风险提醒段时，仍以回复为准，安全提醒不丢
    warning = risk or fallback["warning"]
    spoken = f"{warning} {current}".strip() if warning else current
    if len(spoken) > 400:
        spoken = spoken[:400].rstrip("；，, ") + "。"
    return {"text": spoken, "has_step": True, "warning": warning}
