# -*- coding: utf-8 -*-
"""用户体系：SQLite 用户表 + 密码哈希 + 两级角色（工人 / 管理员）。

企业化改造第一模块：
- 账号密码登录（werkzeug PBKDF2 哈希，明文密码不入库）
- 角色两级：worker（工人，对话/查看）、admin（管理员，图谱审核/删除类操作）
- 演示口令通道（MAINT_AGENT_PASS）保留为免登录入口，映射为"演示访客"工人角色
- secret_key 持久化到 data/.secret_key（修复：原先每次重启随机生成导致全员会话掉线）
"""
import os
import secrets
import sqlite3
import threading
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash

DATA_DIR = Path(__file__).parent / "data"
USERS_DB = DATA_DIR / "users.db"
SECRET_KEY_FILE = DATA_DIR / ".secret_key"

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

ROLES = ("worker", "admin")   # 权限从低到高


def _connect() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            _conn = sqlite3.connect(USERS_DB, check_same_thread=False)
            _conn.execute("PRAGMA journal_mode=WAL")
            _conn.execute("""CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                pw_hash  TEXT NOT NULL,
                role     TEXT NOT NULL DEFAULT 'worker',
                display_name TEXT NOT NULL DEFAULT '',
                created_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            )""")
            _conn.commit()
        return _conn


def create_user(username: str, password: str, role: str = "worker",
                display_name: str = "") -> dict:
    """创建账号（幂等：重名报错）。密码只存哈希。"""
    if role not in ROLES:
        raise ValueError(f"角色必须是 {ROLES} 之一")
    if not username or len(password) < 6:
        raise ValueError("用户名不能为空，密码至少 6 位")
    with _lock:
        conn = _connect()
        try:
            conn.execute("INSERT INTO users(username, pw_hash, role, display_name) VALUES(?,?,?,?)",
                         (username, generate_password_hash(password), role, display_name or username))
            conn.commit()
        except sqlite3.IntegrityError as e:
            raise ValueError(f"用户名 {username} 已存在") from e
    return {"username": username, "role": role, "display_name": display_name or username}


def verify_user(username: str, password: str) -> dict | None:
    """校验账号密码；成功返回用户信息，失败返回 None。"""
    with _lock:
        row = _connect().execute(
            "SELECT username, pw_hash, role, display_name FROM users WHERE username = ?",
            (username,)).fetchone()
    if not row:
        return None
    if not check_password_hash(row[1], password):
        return None
    return {"username": row[0], "role": row[2], "display_name": row[3]}


def ensure_seed():
    """首次启动播种默认账号（存在则跳过）。默认密码仅用于试运行，生产环境应改密或走管理端。"""
    with _lock:
        conn = _connect()
        n = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if n == 0:
            conn.executemany(
                "INSERT INTO users(username, pw_hash, role, display_name) VALUES(?,?,?,?)",
                [("admin", generate_password_hash("admin123"), "admin", "管理员"),
                 ("worker", generate_password_hash("worker123"), "worker", "张师傅")])
            conn.commit()


def get_user(username: str) -> dict | None:
    with _lock:
        row = _connect().execute(
            "SELECT username, role, display_name FROM users WHERE username = ?", (username,)).fetchone()
    return {"username": row[0], "role": row[1], "display_name": row[2]} if row else None


def load_secret_key() -> str:
    """Flask secret_key：环境变量优先 → data/.secret_key 持久化（重启不掉线）。"""
    env = os.environ.get("MAINT_SECRET_KEY")
    if env:
        return env
    try:
        if SECRET_KEY_FILE.exists():
            key = SECRET_KEY_FILE.read_text(encoding="utf-8").strip()
            if key:
                return key
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        key = secrets.token_hex(32)
        SECRET_KEY_FILE.write_text(key, encoding="utf-8")
        return key
    except OSError:   # 只读文件系统（容器）时退回随机值
        return secrets.token_hex(32)


def swap_db_for_test(new_db: Path, new_sk: Path | None = None):
    """线程安全切换到临时用户库。"""
    global USERS_DB, SECRET_KEY_FILE, _conn
    with _lock:
        old = (USERS_DB, SECRET_KEY_FILE, _conn)
        _conn = None
        USERS_DB = Path(new_db)
        if new_sk is not None:
            SECRET_KEY_FILE = Path(new_sk)
        return old


def restore_db_for_test(old_state) -> None:
    """线程安全关闭临时用户库连接并恢复旧状态。"""
    global USERS_DB, SECRET_KEY_FILE, _conn
    old_db, old_sk, old_conn = old_state
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = old_conn
        USERS_DB = old_db
        SECRET_KEY_FILE = old_sk


def reset_for_test():
    """测试用：清空用户表（不删除 .secret_key）。"""
    global _conn
    with _lock:
        if _conn is not None:
            _conn.execute("DELETE FROM users")
            _conn.commit()
