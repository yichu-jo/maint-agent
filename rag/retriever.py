# -*- coding: utf-8 -*-
"""轻量 BM25 检索器：纯 Python 实现，无外部依赖。

用途：检索非结构化文档（报警手册、保养规范、历史维修记录），
作为知识图谱之外细节信息的补充引擎。
中文分词采用字符二元组（bigram），对维修领域短查询足够有效。
"""
from pathlib import Path
from math import log

CORPUS_DIR = Path(__file__).parent / "corpus"
CHUNK_SIZE = 220          # 每块约 220 字
K1, B = 1.5, 0.75         # BM25 经典参数

# 文档类型意图路由：查询中的意图词 → 应偏向的文档类型（manual 手册 / history 维修记录 / maint 保养规范）
_DOC_TYPE_INTENTS = (
    ("history", ("案例", "记录", "那次", "上次", "解决的", "修的", "维修")),
    ("maint", ("点检", "保养", "规范", "周期", "多久", "项目", "标准", "基准", "更换")),
    ("manual", ("原因", "排查", "怎么办", "怎么回事", "怎么处理", "是什么原因", "为什么")),
)
INTENT_BOOST = 2.5   # 命中意图的文档得分加成系数（在评测集上调校）


def _doc_type(name: str) -> str:
    """语料文件名 → 文档类型。"""
    if "history" in name:
        return "history"
    if "maintenance" in name or "maint" in name:
        return "maint"
    return "manual"


def _bigrams(text: str) -> list[str]:
    cleaned = "".join(ch for ch in text if not ch.isspace())
    return [cleaned[i : i + 2] for i in range(len(cleaned) - 1)] or ([cleaned] if cleaned else [])


def _chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """按小节聚合文本块：以【小节】标题为界开新块，块满 size 截断，碎块并入相邻块。

    保持"标题 + 正文"在同一块内，避免大语料下跨小节词汇互相串扰。
    """
    out: list[str] = []
    buf = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("【") and buf:
            out.append(buf)
            buf = ""
        buf += line + "\n"
        if len("".join(buf.split())) >= size:
            out.append(buf)
            buf = ""
    if buf.strip():
        if out and len("".join(buf.split())) < 30:   # 碎块并入前一块，不丢内容
            out[-1] += buf
        else:
            out.append(buf)
    return [c for c in out if len("".join(c.split())) >= 30]


class BM25Retriever:
    def __init__(self, corpus_dir: Path = CORPUS_DIR):
        self.chunks: list[dict] = []   # {"doc": 文件名, "text": 块内容, "tf": 词频, "len": 长度}
        self._build(corpus_dir)

    def _build(self, corpus_dir: Path):
        for path in sorted(corpus_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            # 按小节聚合后切块，保持语义完整
            for chunk in _chunk_text(text):
                chunk = chunk.strip()
                if len(chunk) < 30:
                    continue
                tokens = _bigrams(chunk)
                tf: dict[str, int] = {}
                for t in tokens:
                    tf[t] = tf.get(t, 0) + 1
                # 小节标题是强判别特征：【标题】词额外加权，避免跨小节词汇串扰
                heads = "".join(ln for ln in chunk.splitlines() if ln.strip().startswith("【"))
                if heads:
                    for t in _bigrams(heads):
                        tf[t] = tf.get(t, 0) + 2
                self.chunks.append(
                    {"doc": path.name, "text": chunk, "tf": tf, "len": len(tokens)}
                )
        # 计算 IDF
        n_docs = len(self.chunks)
        df: dict[str, int] = {}
        for c in self.chunks:
            for term in c["tf"]:
                df[term] = df.get(term, 0) + 1
        self.idf = {t: log((n_docs - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q_terms = set(_bigrams(query))
        if not q_terms:
            return []
        # 文档类型意图路由：查询里的"那次/维修记录/点检标准"等词指向特定文档类型，
        # 命中意图的文档得分加成（单一意图词只应把对应类型排到前面）
        intents = {t for t, ws in _DOC_TYPE_INTENTS if any(w in query for w in ws)}
        avg_len = sum(c["len"] for c in self.chunks) / max(len(self.chunks), 1)
        scored = []
        for c in self.chunks:
            score = 0.0
            for term in q_terms:
                if term not in c["tf"]:
                    continue
                score += self.idf.get(term, 0) * c["tf"][term] * (K1 + 1) / (
                    c["tf"][term] + K1 * (1 - B + B * c["len"] / avg_len)
                )
            if score > 0:
                if intents and _doc_type(c["doc"]) in intents:
                    score *= INTENT_BOOST
                scored.append((score, c))
        scored.sort(key=lambda x: -x[0])
        return [
            {"doc": c["doc"], "text": c["text"], "score": round(s, 3)}
            for s, c in scored[:top_k]
        ]
