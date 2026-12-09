# -*- coding: utf-8 -*-
"""可观测基础：结构化访问日志 + LLM 调用/Token 计量。

企业化改造第二批（一）：
- 每请求一个 request_id（12 位），贯穿访问日志；异常同样带 rid，方便定位
- 访问日志 JSON 行写入 data/logs/app.log（轮转 5MB×3），控制台同步输出
- LLM 计量：调用次数 / prompt+completion tokens / 失败次数，进程内存累计，
  /api/health 对外暴露——"每月 API 成本多少"这类企业必问从此有数据
"""
import json
import logging
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).parent / "data" / "logs"
LOG_FILE = LOG_DIR / "app.log"

_started_at = time.time()
_lock = threading.Lock()
LLM_USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}


def _config_logger() -> logging.Logger:
    logger = logging.getLogger("maint.access")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5 * 1024 * 1024,
                                           backupCount=3, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(file_handler)
    except OSError:   # 只读文件系统：退化为仅控制台
        pass
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)
    logger.propagate = False
    return logger


_access_logger = _config_logger()


def log_access(rid: str, method: str, path: str, status: int, ms: int,
               user: str = "", role: str = ""):
    """一条请求一行 JSON：ts/rid/method/path/status/ms/user/role。"""
    entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "rid": rid,
             "method": method, "path": path, "status": status, "ms": ms}
    if user:
        entry["user"], entry["role"] = user, role
    _access_logger.info(json.dumps(entry, ensure_ascii=False))


def record_llm(usage) -> None:
    """LLM 成功调用记账（usage 为 OpenAI 响应的 usage 对象，缺省字段按 0）。"""
    with _lock:
        LLM_USAGE["calls"] += 1
        LLM_USAGE["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        LLM_USAGE["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0


def record_llm_failure() -> None:
    with _lock:
        LLM_USAGE["failures"] += 1


def usage_snapshot() -> dict:
    with _lock:
        u = dict(LLM_USAGE)
    u["uptime_s"] = int(time.time() - _started_at)
    return u
