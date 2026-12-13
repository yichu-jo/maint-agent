# -*- coding: utf-8 -*-
"""SQLite 存储层：工单 / 维修台账 / 备件 / 对话备件关联 四类业务数据。

企业化改造第二模块（替代逐条 JSON 文件读写）：
- 单库 data/maint.db，WAL 模式 + busy_timeout，写操作串行加锁（并发安全）
- 首次启动自动把旧 JSON 数据一次性迁入（meta 表记录迁移版本，幂等）
- 业务记录整条 JSON 存储 + 关键列建索引：事务安全与字段灵活兼得
- 对外接口与旧 JSON 读写函数签名兼容，tools / webapp 无感切换
"""
import json
import sqlite3
import threading
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DB_FILE = DATA_DIR / "maint.db"

WORKORDER_DIR = DATA_DIR / "workorders"
REPAIR_LOG_JSON = DATA_DIR / "repair_log.json"
PARTS_JSON = DATA_DIR / "parts_inventory.json"
CONV_PARTS_JSON = DATA_DIR / "conversation_parts.json"
PENDING_REVIEW_JSONL = DATA_DIR / "pending_kg_review.jsonl"

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None


def _connect() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            _conn = sqlite3.connect(DB_FILE, check_same_thread=False)
            _conn.execute("PRAGMA journal_mode=WAL")
            _conn.execute("PRAGMA busy_timeout=5000")
            _conn.execute("""CREATE TABLE IF NOT EXISTS workorders (
                wo_no TEXT PRIMARY KEY, created_at TEXT, priority TEXT, data TEXT NOT NULL)""")
            _conn.execute("""CREATE TABLE IF NOT EXISTS repair_records (
                rid TEXT PRIMARY KEY, rdate TEXT, device TEXT, data TEXT NOT NULL)""")
            _conn.execute("""CREATE TABLE IF NOT EXISTS parts (
                pid TEXT PRIMARY KEY, data TEXT NOT NULL)""")
            _conn.execute("""CREATE TABLE IF NOT EXISTS conv_parts (
                cid TEXT PRIMARY KEY, ctime TEXT, data TEXT NOT NULL)""")
            _conn.execute("""CREATE TABLE IF NOT EXISTS kg_snapshots (
                version TEXT PRIMARY KEY, created_at TEXT NOT NULL, action TEXT NOT NULL, data TEXT NOT NULL)""")
            _conn.execute("""CREATE TABLE IF NOT EXISTS pending_reviews (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, record_id TEXT UNIQUE NOT NULL, data TEXT NOT NULL)""")
            _conn.execute("""CREATE TABLE IF NOT EXISTS rag_dynamic_docs (
                doc_id TEXT PRIMARY KEY, doc_name TEXT NOT NULL, text TEXT NOT NULL, created_at TEXT NOT NULL)""")
            _conn.execute("""CREATE TABLE IF NOT EXISTS agent_sessions (
                sid TEXT PRIMARY KEY, username TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL, data TEXT NOT NULL)""")
            _conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            _conn.execute("CREATE TABLE IF NOT EXISTS ext_meta (key TEXT PRIMARY KEY, value TEXT)")
            _conn.commit()
            _migrate_legacy()
        return _conn


def _migrate_once(key: str, do_import) -> None:
    """meta 表标记的单次迁移（幂等）：标记不存在则执行导入。"""
    conn = _conn
    if conn.execute("SELECT 1 FROM meta WHERE key = ?", (key,)).fetchone():
        return
    do_import()
    conn.execute("INSERT INTO meta(key, value) VALUES(?, ?)", (key, "done"))
    conn.commit()


_PARTS_SEED_VER = "1.30"


def _ensure_parts_seeded(conn: sqlite3.Connection) -> None:
    """增量同步内置备件台账新条目（通过 ext_meta 幂等标记，不覆盖现有库存与删改）。"""
    row = conn.execute("SELECT value FROM ext_meta WHERE key = 'parts_seed_ver'").fetchone()
    if row and row[0] == _PARTS_SEED_VER:
        return
    if PARTS_JSON.exists():
        try:
            for p in json.loads(PARTS_JSON.read_text(encoding="utf-8")).get("parts", []):
                pid = p.get("id")
                if pid:
                    conn.execute("INSERT OR IGNORE INTO parts(pid, data) VALUES(?,?)",
                                 (pid, json.dumps(p, ensure_ascii=False)))
        except Exception:  # noqa: BLE001
            pass
    conn.execute("INSERT OR REPLACE INTO ext_meta(key, value) VALUES('parts_seed_ver', ?)",
                 (_PARTS_SEED_VER,))
    conn.commit()


def _migrate_legacy():
    """旧 JSON 数据一次性迁入（原文件保留为冷备份，此后只读写 SQLite）。"""
    def import_workorders():
        if WORKORDER_DIR.is_dir():
            for path in WORKORDER_DIR.glob("WO-*.json"):
                try:
                    o = json.loads(path.read_text(encoding="utf-8"))
                    _insert_workorder(o)
                except Exception:  # noqa: BLE001 - 单条坏文件不阻塞整体迁移
                    continue

    def import_repairs():
        if REPAIR_LOG_JSON.exists():
            try:
                recs = json.loads(REPAIR_LOG_JSON.read_text(encoding="utf-8"))["records"]
                for r in recs:
                    _conn.execute(
                        "INSERT OR IGNORE INTO repair_records(rid, rdate, device, data) VALUES(?,?,?,?)",
                        (r.get("id"), r.get("date", ""), r.get("device", ""),
                         json.dumps(r, ensure_ascii=False)))
                _conn.commit()
            except Exception:  # noqa: BLE001
                pass

    def import_parts():
        if PARTS_JSON.exists():
            try:
                for p in json.loads(PARTS_JSON.read_text(encoding="utf-8"))["parts"]:
                    _conn.execute("INSERT OR IGNORE INTO parts(pid, data) VALUES(?,?)",
                                  (p.get("id"), json.dumps(p, ensure_ascii=False)))
                _conn.commit()
            except Exception:  # noqa: BLE001
                pass

    def import_conv_parts():
        if CONV_PARTS_JSON.exists():
            try:
                recs = json.loads(CONV_PARTS_JSON.read_text(encoding="utf-8"))["records"]
                for r in recs:
                    _conn.execute(
                        "INSERT OR IGNORE INTO conv_parts(cid, ctime, data) VALUES(?,?,?)",
                        (r.get("id"), r.get("time", ""), json.dumps(r, ensure_ascii=False)))
                _conn.commit()
            except Exception:  # noqa: BLE001
                pass

    _migrate_once("legacy_workorders", import_workorders)
    _migrate_once("legacy_repairs", import_repairs)
    _migrate_once("legacy_parts", import_parts)
    _migrate_once("legacy_conv_parts", import_conv_parts)
    _ensure_parts_seeded(_conn)
    _ensure_pending_migrated(_conn)


# ---------- 工单 ----------

def _insert_workorder(order: dict):
    _conn.execute(
        "INSERT OR REPLACE INTO workorders(wo_no, created_at, priority, data) VALUES(?,?,?,?)",
        (order.get("工单号"), (order.get("创建时间") or "")[:16],
         order.get("优先级", ""), json.dumps(order, ensure_ascii=False)))


def add_workorder(order: dict) -> None:
    with _lock:
        _insert_workorder(order)
        _conn.commit()


def list_workorders() -> list[dict]:
    """按工单号倒序（即最新在前，与旧文件名倒序一致）。"""
    with _lock:
        rows = _connect().execute(
            "SELECT data FROM workorders ORDER BY wo_no DESC").fetchall()
    return [json.loads(r[0]) for r in rows]


def delete_workorder(wo_no: str) -> bool:
    with _lock:
        cur = _connect().execute("DELETE FROM workorders WHERE wo_no = ?", (wo_no,))
        _conn.commit()
    return cur.rowcount > 0


# ---------- 维修台账 ----------

def add_repair(record: dict) -> None:
    with _lock:
        _connect().execute(
            "INSERT OR REPLACE INTO repair_records(rid, rdate, device, data) VALUES(?,?,?,?)",
            (record.get("id"), record.get("date", ""), record.get("device", ""),
             json.dumps(record, ensure_ascii=False)))
        _conn.commit()


def list_repairs() -> list[dict]:
    """按记录号升序（时间正序）。"""
    with _lock:
        rows = _connect().execute(
            "SELECT data FROM repair_records ORDER BY rid ASC").fetchall()
    return [json.loads(r[0]) for r in rows]


# ---------- 备件库存 ----------

def list_parts() -> list[dict]:
    with _lock:
        rows = _connect().execute("SELECT data FROM parts").fetchall()
    return [json.loads(r[0]) for r in rows]


# ---------- 对话关联备件 ----------

def add_conv_part(record: dict) -> None:
    with _lock:
        _connect().execute(
            "INSERT OR REPLACE INTO conv_parts(cid, ctime, data) VALUES(?,?,?)",
            (record.get("id"), record.get("time", ""), json.dumps(record, ensure_ascii=False)))
        _conn.commit()


def list_conv_parts() -> list[dict]:
    with _lock:
        rows = _connect().execute("SELECT data FROM conv_parts ORDER BY cid ASC").fetchall()
    return [json.loads(r[0]) for r in rows]


def delete_conv_part(pid: str) -> bool:
    with _lock:
        cur = _connect().execute("DELETE FROM conv_parts WHERE cid = ?", (pid,))
        _conn.commit()
    return cur.rowcount > 0


# ---------- 图谱版本快照 ----------

def save_kg_snapshot(version: str, data: dict, action: str = "", keep: int = 20) -> None:
    """保存指定版本的完整图谱快照，并仅保留最新 keep 份。"""
    import time
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(data, ensure_ascii=False)
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT OR REPLACE INTO kg_snapshots(version, created_at, action, data) VALUES(?,?,?,?)",
            (str(version), ts, action or "", payload),
        )
        rows = conn.execute(
            "SELECT version FROM kg_snapshots ORDER BY rowid DESC"
        ).fetchall()
        if len(rows) > keep:
            stale = [(r[0],) for r in rows[keep:]]
            conn.executemany("DELETE FROM kg_snapshots WHERE version = ?", stale)
        conn.commit()


def list_kg_snapshots() -> list[dict]:
    """按创建时间/写入顺序倒序返回可用的图谱版本快照元数据。"""
    with _lock:
        rows = _connect().execute(
            "SELECT version, created_at, action FROM kg_snapshots ORDER BY rowid DESC"
        ).fetchall()
    return [{"version": r[0], "created_at": r[1], "action": r[2]} for r in rows]


def get_kg_snapshot(version: str) -> dict | None:
    """按版本号读取完整图谱快照。"""
    with _lock:
        row = _connect().execute(
            "SELECT data FROM kg_snapshots WHERE version = ?", (str(version),)
        ).fetchone()
    return json.loads(row[0]) if row else None


# ---------- 知识回流待审核队列 ----------

def _ensure_pending_migrated(conn: sqlite3.Connection) -> None:
    """懒迁移旧 pending_kg_review.jsonl（状态标记在 ext_meta，不干扰 meta 表计数）。"""
    if conn.execute("SELECT 1 FROM ext_meta WHERE key = 'legacy_pending_reviews'").fetchone():
        return
    if PENDING_REVIEW_JSONL.exists():
        try:
            for line in PENDING_REVIEW_JSONL.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    it = json.loads(line)
                    rid = it.get("record_id")
                    if rid:
                        conn.execute(
                            "INSERT OR IGNORE INTO pending_reviews(record_id, data) VALUES(?,?)",
                            (rid, json.dumps(it, ensure_ascii=False)),
                        )
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            pass
    conn.execute("INSERT OR IGNORE INTO ext_meta(key, value) VALUES('legacy_pending_reviews', 'done')")
    conn.commit()


def list_pending_reviews() -> list[dict]:
    with _lock:
        rows = _connect().execute("SELECT data FROM pending_reviews ORDER BY seq ASC").fetchall()
    return [json.loads(r[0]) for r in rows]


def add_pending_review(item: dict) -> bool:
    """按 record_id 去重写入待审核队列；返回是否新写入。"""
    rid = item.get("record_id")
    if not rid:
        return False
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT OR IGNORE INTO pending_reviews(record_id, data) VALUES(?,?)",
            (rid, json.dumps(item, ensure_ascii=False)),
        )
        conn.commit()
    return cur.rowcount > 0


def replace_pending_reviews(items: list[dict]) -> None:
    """单事务原子替换整个待审核队列。"""
    with _lock:
        conn = _connect()
        conn.execute("DELETE FROM pending_reviews")
        for it in items:
            rid = it.get("record_id")
            if rid:
                conn.execute(
                    "INSERT OR REPLACE INTO pending_reviews(record_id, data) VALUES(?,?)",
                    (rid, json.dumps(it, ensure_ascii=False)),
                )
        conn.commit()


def delete_pending_review(record_id: str) -> bool:
    with _lock:
        cur = _connect().execute("DELETE FROM pending_reviews WHERE record_id = ?", (record_id,))
        _conn.commit()
    return cur.rowcount > 0


# ---------- RAG 动态案例语料 ----------

def add_rag_doc(doc_id: str, doc_name: str, text: str) -> None:
    import time
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with _lock:
        _connect().execute(
            "INSERT OR REPLACE INTO rag_dynamic_docs(doc_id, doc_name, text, created_at) VALUES(?,?,?,?)",
            (str(doc_id), str(doc_name), str(text), ts),
        )
        _conn.commit()


def list_rag_docs() -> list[dict]:
    with _lock:
        rows = _connect().execute(
            "SELECT doc_id, doc_name, text, created_at FROM rag_dynamic_docs ORDER BY rowid ASC"
        ).fetchall()
    return [{"doc_id": r[0], "doc_name": r[1], "text": r[2], "created_at": r[3]} for r in rows]


# ---------- Agent 会话与 FSM 状态持久化 ----------

def save_session_state(sid: str, state: dict, username: str = "") -> None:
    import time
    if not sid:
        return
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    payload = json.dumps(state, ensure_ascii=False)
    with _lock:
        _connect().execute(
            "INSERT OR REPLACE INTO agent_sessions(sid, username, updated_at, data) VALUES(?,?,?,?)",
            (str(sid), str(username or ""), ts, payload),
        )
        _conn.commit()


def load_session_state(sid: str) -> dict | None:
    if not sid:
        return None
    with _lock:
        row = _connect().execute(
            "SELECT data FROM agent_sessions WHERE sid = ?", (str(sid),)
        ).fetchone()
    if not row:
        return None
    try:
        parsed = json.loads(row[0])
        return parsed if isinstance(parsed, dict) else None
    except Exception:  # noqa: BLE001 - 损坏会话记录不影响新建会话
        return None


def delete_session_state(sid: str) -> bool:
    if not sid:
        return False
    with _lock:
        cur = _connect().execute("DELETE FROM agent_sessions WHERE sid = ?", (str(sid),))
        _conn.commit()
    return cur.rowcount > 0


def count_sessions() -> int:
    with _lock:
        row = _connect().execute("SELECT COUNT(*) FROM agent_sessions").fetchone()
    return int(row[0]) if row else 0


def swap_db_for_test(new_db: Path):
    """线程安全切换到临时 SQLite 库，返回 (old_db, old_conn) 供恢复。"""
    global DB_FILE, _conn
    with _lock:
        old = (DB_FILE, _conn)
        _conn = None
        DB_FILE = Path(new_db)
        return old


def restore_db_for_test(old_state) -> None:
    """线程安全关闭临时 SQLite 连接并恢复旧库状态（严禁在持锁外 close 连接）。"""
    global DB_FILE, _conn
    old_db, old_conn = old_state
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = old_conn
        DB_FILE = old_db


def reset_for_test():
    """测试用：清库（含 meta，回到未迁移状态）。"""
    global _conn
    with _lock:
        _connect()   # 先建表（可能触发迁移），再清空
        for t in ("workorders", "repair_records", "parts", "conv_parts",
                  "kg_snapshots", "pending_reviews", "rag_dynamic_docs",
                  "agent_sessions", "meta", "ext_meta"):
            _conn.execute(f"DELETE FROM {t}")
        _conn.commit()
