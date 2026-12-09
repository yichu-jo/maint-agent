# -*- coding: utf-8 -*-
"""混合检索器：纯 Python 三层增强 BM25 + 稠密向量检索 + RRF 倒数排名融合。

设计原则：
1. 零强制外部依赖：默认模式纯 Python BM25 + 三层规则增强即可毫秒级运行；
2. 双模式向量接入：支持离线轻量 Subword 稠密基线（CharNgramDenseEmbedder）与
   OpenAI 兼容 Embedding API（OpenAIEmbedder + 磁盘缓存），通过环境变量无感切换；
3. 优雅降级：向量通道异常时自动退化为 BM25，不阻断线上推理链路。
"""
import hashlib
import json
import math
import os
import threading
from math import log
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "embedding_cache.json"
CHUNK_SIZE = 220          # 每块约 220 字
K1, B = 1.5, 0.75         # BM25 经典参数

# 文档类型意图路由：查询中的意图词 → 应偏向的文档类型（manual 手册 / history 维修记录 / maint 保养规范）
_DOC_TYPE_INTENTS = (
    ("history", ("案例", "记录", "那次", "上次", "解决的", "修的", "维修")),
    ("maint", ("点检", "保养", "规范", "周期", "多久", "项目", "标准", "基准", "更换")),
    ("manual", ("原因", "排查", "怎么办", "怎么回事", "怎么处理", "是什么原因", "为什么")),
)
INTENT_BOOST = 2.5   # 命中意图的文档得分加成系数（在评测集上调校）

# 领域同义词典：车间口语 → 手册规范词
_SYNONYM_GROUPS = (
    ("尺寸", ("孔径", "外径", "轮廓度", "椭圆度", "锥度")),
    ("漂移", ("变大", "偏大", "越加工越大", "漂大", "走偏")),
    ("异响", ("噪声", "吱吱响", "闷响", "吱吱叫", "异音")),
    ("过热", ("烫手", "发热", "温升", "超温")),
    ("卡滞", ("转不动", "不转", "卡死", "卡住")),
    ("渗漏", ("漏液", "漏水", "渗油", "渗水", "滴漏")),
    ("不足", ("没劲", "无力", "上不去", "不够")),
    ("变质", ("发臭", "异味", "变味", "发黑")),
    ("堵塞", ("堵死", "堵住", "不通")),
)


def _expand_query_synonyms(query: str) -> str:
    extras = [
        canonical
        for canonical, aliases in _SYNONYM_GROUPS
        if canonical not in query and any(a in query for a in aliases)
    ]
    return f"{query} {' '.join(extras)}" if extras else query


def _doc_type(name: str) -> str:
    """语料文件名 → 文档类型。"""
    if "history" in name or "reflow" in name:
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


def _load_corpus_chunks(corpus_dir: Path) -> list[tuple[str, str]]:
    """统一加载静态语料文件与 SQLite 动态回流语料，返回 [(doc_name, chunk_text), ...]。"""
    items: list[tuple[str, str]] = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for chunk in _chunk_text(text):
            c = chunk.strip()
            if len(c) >= 30:
                items.append((path.name, c))
    try:
        import store  # noqa: PLC0415
        for rec in store.list_rag_docs():
            for chunk in _chunk_text(rec["text"]):
                c = chunk.strip()
                if len(c) >= 30:
                    items.append((rec["doc_name"], c))
    except Exception:  # noqa: BLE001 - 独立单测或无 DB 时安全降级
        pass
    return items


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------- 1. BM25 检索器（支持消融开关） ----------

class BM25Retriever:
    def __init__(self, corpus_dir: Path = CORPUS_DIR, use_title_boost: bool = True,
                 use_intent_routing: bool = True, use_synonyms: bool = True):
        self.corpus_dir = corpus_dir
        self.use_title_boost = use_title_boost
        self.use_intent_routing = use_intent_routing
        self.use_synonyms = use_synonyms
        self._lock = threading.RLock()
        self.chunks: list[dict] = []   # {"doc": 文件名, "text": 块内容, "tf": 词频, "len": 长度}
        self.idf: dict[str, float] = {}
        self._build(corpus_dir)

    def _chunk_entries(self, doc_name: str, text: str) -> list[dict]:
        entries: list[dict] = []
        for chunk in _chunk_text(text):
            chunk = chunk.strip()
            if len(chunk) < 30:
                continue
            tokens = _bigrams(chunk)
            tf: dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            if self.use_title_boost:
                # 小节标题是强判别特征：【标题】词额外加权，避免跨小节词汇串扰
                heads = "".join(ln for ln in chunk.splitlines() if ln.strip().startswith("【"))
                if heads:
                    for t in _bigrams(heads):
                        tf[t] = tf.get(t, 0) + 2
            entries.append({"doc": doc_name, "text": chunk, "tf": tf, "len": len(tokens)})
        return entries

    def _recompute_idf(self, chunks: list[dict]) -> dict[str, float]:
        n_docs = len(chunks)
        df: dict[str, int] = {}
        for c in chunks:
            for term in c["tf"]:
                df[term] = df.get(term, 0) + 1
        return {t: log((n_docs - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}

    def _build(self, corpus_dir: Path):
        chunks: list[dict] = []
        for doc_name, chunk_text in _load_corpus_chunks(corpus_dir):
            chunks.extend(self._chunk_entries(doc_name, chunk_text))
        idf = self._recompute_idf(chunks)
        with self._lock:
            self.chunks = chunks
            self.idf = idf

    def reload(self, corpus_dir: Path | None = None) -> int:
        """热重载静态语料与动态回流语料，返回当前索引块数。"""
        target = corpus_dir or self.corpus_dir
        self._build(target)
        with self._lock:
            return len(self.chunks)

    def add_document(self, doc_name: str, text: str) -> int:
        """内存增量追加文档块并重算 IDF，返回新增块数。"""
        added = self._chunk_entries(doc_name, text)
        if not added:
            return 0
        with self._lock:
            new_chunks = list(self.chunks) + added
            self.chunks = new_chunks
            self.idf = self._recompute_idf(new_chunks)
        return len(added)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        effective_q = _expand_query_synonyms(query) if self.use_synonyms else query
        q_terms = set(_bigrams(effective_q))
        if not q_terms:
            return []
        with self._lock:
            chunks = list(self.chunks)
            idf = dict(self.idf)
        intents = (
            {t for t, ws in _DOC_TYPE_INTENTS if any(w in query for w in ws)}
            if self.use_intent_routing else set()
        )
        avg_len = sum(c["len"] for c in chunks) / max(len(chunks), 1)
        scored = []
        for c in chunks:
            score = 0.0
            for term in q_terms:
                if term not in c["tf"]:
                    continue
                score += idf.get(term, 0) * c["tf"][term] * (K1 + 1) / (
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


# ---------- 2. 向量编码器（离线确定性基线 & OpenAI 兼容 API） ----------

class BaseEmbedder:
    name: str = "base"

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class CharNgramDenseEmbedder(BaseEmbedder):
    """纯 Python 确定性稠密特征哈希向量器（无外部依赖，作离线向量检索基线）。"""

    def __init__(self, dim: int = 2048):
        self.dim = max(128, int(dim))
        self.name = f"local-subword-dense-{self.dim}"

    def _encode_one(self, text: str) -> list[float]:
        expanded = _expand_query_synonyms(text or "")
        cleaned = "".join(ch for ch in expanded if not ch.isspace())
        vec = [0.0] * self.dim
        if not cleaned:
            return vec
        counts: dict[str, float] = {}
        for i in range(len(cleaned) - 1):
            tok = f"2:{cleaned[i:i + 2]}"
            counts[tok] = counts.get(tok, 0.0) + 1.2
        for i in range(len(cleaned) - 2):
            tok = f"3:{cleaned[i:i + 3]}"
            counts[tok] = counts.get(tok, 0.0) + 1.0
        if not counts:
            counts[f"1:{cleaned}"] = 1.0
        for tok, raw_w in counts.items():
            w = 1.0 + math.log(raw_w)
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * w
        return _l2_normalize(vec)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI 兼容 Embedding API 编码器，内置磁盘缓存避免重复调用。"""

    def __init__(self, api_key: str, base_url: str = "https://api-inference.modelscope.cn/v1",
                 model: str = "BAAI/bge-m3", cache_path: Path | None = DEFAULT_CACHE_PATH,
                 client=None):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "https://api-inference.modelscope.cn/v1").strip()
        self.model = (model or "BAAI/bge-m3").strip()
        self.name = f"openai:{self.model}"
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: dict[str, list[float]] = self._load_cache()
        self.client = client
        if self.client is None:
            from openai import OpenAI  # noqa: PLC0415
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=30)

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}::{text}".encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, list[float]]:
        if not self.cache_path or not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_name(self.cache_path.name + ".tmp")
            tmp.write_text(json.dumps(self._cache), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except Exception:  # noqa: BLE001
            pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        keys = [self._cache_key(t) for t in texts]
        missing_idx: list[int] = []
        with self._lock:
            for i, k in enumerate(keys):
                if k not in self._cache:
                    missing_idx.append(i)
        if missing_idx:
            batch_size = 32
            for start in range(0, len(missing_idx), batch_size):
                sub_indices = missing_idx[start:start + batch_size]
                sub_texts = [texts[i] for i in sub_indices]
                resp = self.client.embeddings.create(model=self.model, input=sub_texts)
                items = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
                with self._lock:
                    for idx_in_texts, item in zip(sub_indices, items):
                        self._cache[keys[idx_in_texts]] = _l2_normalize(list(item.embedding))
            with self._lock:
                self._save_cache()
        with self._lock:
            return [list(self._cache[k]) for k in keys]


# ---------- 3. 稠密向量检索器 ----------

class VectorRetriever:
    def __init__(self, embedder: BaseEmbedder, corpus_dir: Path = CORPUS_DIR,
                 use_intent_routing: bool = False):
        self.embedder = embedder
        self.corpus_dir = corpus_dir
        self.use_intent_routing = use_intent_routing
        self._lock = threading.RLock()
        self.chunks: list[dict] = []   # {"doc": 文件名, "text": 块内容, "vec": list[float]}
        self._build(corpus_dir)

    def _build(self, corpus_dir: Path):
        raw = _load_corpus_chunks(corpus_dir)
        texts = [c for _, c in raw]
        vecs = self.embedder.embed(texts) if texts else []
        entries = [
            {"doc": doc, "text": text, "vec": vec}
            for (doc, text), vec in zip(raw, vecs)
        ]
        with self._lock:
            self.chunks = entries

    def reload(self, corpus_dir: Path | None = None) -> int:
        target = corpus_dir or self.corpus_dir
        self._build(target)
        with self._lock:
            return len(self.chunks)

    def add_document(self, doc_name: str, text: str) -> int:
        pieces = [c.strip() for c in _chunk_text(text) if len(c.strip()) >= 30]
        if not pieces:
            return 0
        vecs = self.embedder.embed(pieces)
        added = [{"doc": doc_name, "text": p, "vec": v} for p, v in zip(pieces, vecs)]
        with self._lock:
            self.chunks = list(self.chunks) + added
        return len(added)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not (query or "").strip():
            return []
        q_vec = self.embedder.embed([query])[0]
        with self._lock:
            chunks = list(self.chunks)
        intents = (
            {t for t, ws in _DOC_TYPE_INTENTS if any(w in query for w in ws)}
            if self.use_intent_routing else set()
        )
        scored = []
        for c in chunks:
            sim = _dot(q_vec, c["vec"])
            if intents and _doc_type(c["doc"]) in intents:
                sim *= INTENT_BOOST
            scored.append((sim, c))
        scored.sort(key=lambda x: -x[0])
        return [
            {"doc": c["doc"], "text": c["text"], "score": round(s, 4)}
            for s, c in scored[:top_k]
        ]


# ---------- 4. RRF 混合检索器（BM25 + 向量 + 优雅降级） ----------

class HybridRetriever:
    def __init__(self, bm25: BM25Retriever | None = None, vector: VectorRetriever | None = None,
                 rrf_k: int = 60, bm25_weight: float = 1.0, vector_weight: float = 0.5,
                 recall_k: int = 12):
        self.bm25 = bm25 if bm25 is not None else BM25Retriever()
        self.vector = vector
        self.rrf_k = max(1, int(rrf_k))
        self.bm25_weight = float(bm25_weight)
        self.vector_weight = float(vector_weight)
        self.recall_k = max(1, int(recall_k))
        self._degraded = False
        self._last_error = ""

    def _rrf_fuse(self, bm25_hits: list[dict], vector_hits: list[dict], top_k: int) -> list[dict]:
        fused: dict[tuple[str, str], dict] = {}
        for rank, h in enumerate(bm25_hits, 1):
            key = (h["doc"], h["text"])
            entry = fused.setdefault(key, {
                "doc": h["doc"], "text": h["text"], "score": 0.0, "sources": [],
            })
            entry["score"] += self.bm25_weight / (self.rrf_k + rank)
            if "bm25" not in entry["sources"]:
                entry["sources"].append("bm25")
        for rank, h in enumerate(vector_hits, 1):
            key = (h["doc"], h["text"])
            entry = fused.setdefault(key, {
                "doc": h["doc"], "text": h["text"], "score": 0.0, "sources": [],
            })
            entry["score"] += self.vector_weight / (self.rrf_k + rank)
            if "vector" not in entry["sources"]:
                entry["sources"].append("vector")
        ranked = sorted(fused.values(), key=lambda x: -x["score"])
        out = []
        for item in ranked[:top_k]:
            out.append({
                "doc": item["doc"],
                "text": item["text"],
                "score": round(item["score"], 6),
                "sources": item["sources"],
            })
        return out

    def search_with_debug(self, query: str, top_k: int = 3) -> dict:
        fetch_k = max(top_k, self.recall_k)
        bm25_hits = self.bm25.search(query, top_k=fetch_k)
        vector_hits: list[dict] = []
        if self.vector is not None:
            try:
                vector_hits = self.vector.search(query, top_k=fetch_k)
                self._degraded = False
                self._last_error = ""
            except Exception as e:  # noqa: BLE001 - 向量服务异常自动降级为纯 BM25
                self._degraded = True
                self._last_error = str(e)[:160]
                vector_hits = []
        if self.vector is None or self._degraded or not vector_hits:
            hits = bm25_hits[:top_k]
        else:
            hits = self._rrf_fuse(bm25_hits, vector_hits, top_k=top_k)
        return {
            "mode": self.status()["mode"],
            "embedder": self.status()["embedder"],
            "hits": hits,
            "bm25_hits": bm25_hits[:top_k],
            "vector_hits": vector_hits[:top_k],
        }

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        return self.search_with_debug(query, top_k=top_k)["hits"]

    def reload(self, corpus_dir: Path | None = None) -> int:
        n = self.bm25.reload(corpus_dir)
        if self.vector is not None:
            try:
                self.vector.reload(corpus_dir)
            except Exception as e:  # noqa: BLE001
                self._degraded = True
                self._last_error = str(e)[:160]
        return n

    def add_document(self, doc_name: str, text: str) -> int:
        n = self.bm25.add_document(doc_name, text)
        if self.vector is not None:
            try:
                self.vector.add_document(doc_name, text)
            except Exception as e:  # noqa: BLE001
                self._degraded = True
                self._last_error = str(e)[:160]
        return n

    def status(self) -> dict:
        if self.vector is None:
            mode = "bm25-only"
            embedder_name = "none"
        elif self._degraded:
            mode = "hybrid-degraded"
            embedder_name = self.vector.embedder.name
        else:
            mode = "hybrid"
            embedder_name = self.vector.embedder.name
        return {
            "mode": mode,
            "embedder": embedder_name,
            "chunks": len(self.bm25.chunks),
            "rrf_k": self.rrf_k,
        }

    @classmethod
    def from_env(cls, corpus_dir: Path = CORPUS_DIR) -> "HybridRetriever":
        bm25 = BM25Retriever(corpus_dir)
        api_key = os.environ.get("EMBEDDING_API_KEY", "").strip()
        if api_key:
            base_url = os.environ.get("EMBEDDING_BASE_URL", "").strip() or "https://api-inference.modelscope.cn/v1"
            model = os.environ.get("EMBEDDING_MODEL", "").strip() or "BAAI/bge-m3"
            embedder = OpenAIEmbedder(api_key=api_key, base_url=base_url, model=model)
            return cls(bm25=bm25, vector=VectorRetriever(embedder, corpus_dir=corpus_dir))
        if os.environ.get("MAINT_RAG_MODE", "").strip().lower() == "hybrid_local":
            embedder = CharNgramDenseEmbedder()
            return cls(bm25=bm25, vector=VectorRetriever(embedder, corpus_dir=corpus_dir))
        return cls(bm25=bm25, vector=None)
