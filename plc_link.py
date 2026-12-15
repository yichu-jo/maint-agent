# -*- coding: utf-8 -*-
"""Modbus TCP 协议层：传感器数据经标准工业协议读出，替换数据源只改连接串。

架构：
  仿真数据源(或真实 PLC) → Modbus TCP 服务端(保持寄存器) → Modbus TCP 客户端 → 阈值监控/事件引擎

- 本机回路模式（默认）：内置服务端暴露保持寄存器，客户端经 127.0.0.1:5020 标准报文读取，
  数据走完整的 TCP 协议回路；同时允许外部 Modbus 主站（SCADA/Modbus Poll 等）直接读取寄存器。
- 外部 PLC 模式：设置环境变量 MAINT_MODBUS_EXTERNAL_HOST（可选 MAINT_MODBUS_EXTERNAL_PORT，
  默认 502），客户端改为读取真实 PLC 的寄存器——业务逻辑零改动。
- 免依赖：Modbus TCP 报文（MBAP + PDU）为自行实现的精简协议栈，仅支持读保持寄存器(0x03)、
  写单寄存器(0x06)、写多寄存器(0x10)，不引入任何第三方库，部署零安装。
- 容错：服务端启动失败或连续读取失败时自动退回"仿真直连"模式并持续重试，演示永不中断。

寄存器布局：按 (设备, 指标) 顺序 0 起连续编址，数值 ×10 取整（1 个小数位精度），
例如卡盘压力 5.2 bar → 寄存器 52。
"""
import os
import socket
import struct
import threading
import time

# ---------- 配置 ----------
SERVER_HOST = "127.0.0.1"
SERVER_PORT = int(os.environ.get("MAINT_MODBUS_PORT", "5020"))
EXTERNAL_HOST = os.environ.get("MAINT_MODBUS_EXTERNAL_HOST", "")       # 设置后接真实 PLC
EXTERNAL_PORT = int(os.environ.get("MAINT_MODBUS_EXTERNAL_PORT", "502"))
READ_TIMEOUT = 1.5
FAIL_RETRIES = 5          # 连续失败 N 次后标记降级（仍持续重试）

UNIT_ID = 1               # 从站地址
_FC_READ = 3
_FC_WRITE_SINGLE = 6
_FC_WRITE_MULTI = 16

_lock = threading.Lock()
_started = False
_disabled = False          # 测试禁用开关
_devices = {}              # 设备 → [指标...]（由 sensors.setup 注入）
_addr_of = {}              # (设备, 指标) → 寄存器地址
_n_regs = 0
_regs = []                 # 服务端寄存器存储（保持寄存器，0 起编址）
_mode = "sim"              # sim | modbus-loopback | modbus-external | modbus-degraded
_failures = 0
_last_error = ""
_server_thread = None
_srv_socket = None       # 监听 socket（reset 时关闭，保证测试环境封闭）


# ---------- Modbus TCP 协议编解码（精简实现） ----------

def _mbap(tid: int, pdu: bytes, unit: int = UNIT_ID) -> bytes:
    return struct.pack(">HHHB", tid, 0, len(pdu) + 1, unit) + pdu


def _read_pdu(tid: int, body: bytes) -> tuple[int, bytes]:
    """解析一帧请求，返回 (tid, 响应 PDU)。仅实现 0x03/0x06/0x10。"""
    fc = body[0]
    if fc == _FC_READ and len(body) >= 5:
        addr, count = struct.unpack(">HH", body[1:5])
        if addr + count > len(_regs):
            return tid, bytes([fc | 0x80, 2])                       # 非法数据地址
        vals = _regs[addr:addr + count]
        payload = struct.pack(">B", len(vals) * 2) + b"".join(struct.pack(">H", v & 0xFFFF) for v in vals)
        return tid, bytes([fc]) + payload
    if fc == _FC_WRITE_SINGLE and len(body) >= 5:
        addr, val = struct.unpack(">HH", body[1:5])
        if addr >= len(_regs):
            return tid, bytes([fc | 0x80, 2])
        _regs[addr] = val
        return tid, body[:5]
    if fc == _FC_WRITE_MULTI and len(body) >= 6:
        addr, qty = struct.unpack(">HH", body[1:5])
        bc = body[5]
        if addr + qty > len(_regs) or bc != qty * 2:
            return tid, bytes([fc | 0x80, 2])
        vals = struct.unpack(f">{qty}H", body[6:6 + bc])
        _regs[addr:addr + qty] = [v & 0xFFFF for v in vals]
        return tid, body[:5]
    return tid, bytes([fc | 0x80, 1])                                # 非法功能


def _serve_connection(conn: socket.socket):
    try:
        conn.settimeout(10)
        while True:
            head = _recv_exact(conn, 7)
            if head is None:
                return
            tid, _pid, length, unit = struct.unpack(">HHHB", head)
            body = _recv_exact(conn, length - 1)
            if body is None:
                return
            rtid, resp = _read_pdu(tid, body)
            conn.sendall(_mbap(rtid, resp, unit))
    except OSError:
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def _server_loop():
    global _srv_socket
    try:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((SERVER_HOST, SERVER_PORT))
        srv.listen(5)
        _srv_socket = srv
    except OSError as e:
        _note(f"服务端启动失败({e})，退回仿真直连")
        return
    while True:
        try:
            conn, _addr = srv.accept()
        except OSError:
            return   # 监听 socket 被关闭（reset），线程退出
        threading.Thread(target=_serve_connection, args=(conn,), daemon=True).start()


# ---------- 客户端 ----------

class _Client:
    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.sock: socket.socket | None = None
        self.tid = 0
        self.lock = threading.Lock()

    def _connect(self) -> bool:
        if self.sock:
            return True
        try:
            s = socket.create_connection((self.host, self.port), timeout=READ_TIMEOUT)
            s.settimeout(READ_TIMEOUT)
            self.sock = s
            return True
        except OSError:
            self.sock = None
            return False

    def _transact(self, pdu: bytes) -> bytes | None:
        if not self._connect():
            return None
        try:
            with self.lock:
                self.tid = (self.tid + 1) & 0xFFFF
                self.sock.sendall(_mbap(self.tid, pdu))
                head = _recv_exact(self.sock, 7)
                if head is None:
                    raise OSError("连接中断")
                rtid, _pid, length, _unit = struct.unpack(">HHHB", head)
                body = _recv_exact(self.sock, length - 1)
                if rtid != self.tid or body is None or body[0] & 0x80:
                    return None
                return body
        except OSError:
            self._close()
            return None

    def read_holding(self, addr: int, count: int) -> list[int] | None:
        resp = self._transact(struct.pack(">BHH", _FC_READ, addr, count))
        if resp is None or len(resp) < 2 or resp[1] != count * 2:
            return None
        return list(struct.unpack(f">{count}H", resp[2:2 + count * 2]))

    def _close(self):
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


# ---------- 对 sensors 的接口 ----------

def _note(msg: str):
    global _last_error
    _last_error = msg
    print(f"[plc_link] {msg}")


def setup(devices: dict, metrics: dict):
    """由 sensors 注入寄存器布局：devices 设备→指标清单，metrics 指标定义。"""
    global _devices, _addr_of, _n_regs, _regs
    with _lock:
        if _addr_of:
            return
        _devices = {dev: list(mks) for dev, mks in devices.items()}
        _addr_of, addr = {}, 0
        for dev, mks in devices.items():
            for mk in mks:
                _addr_of[(dev, mk)] = addr
                addr += 1
        _n_regs = addr
        _regs = [0] * max(_n_regs, 1)


def ensure_started():
    """启动协议层（幂等）：本机回路模式或外部 PLC 模式。"""
    global _started, _mode, _server_thread
    with _lock:
        if _started or _disabled or not _addr_of:
            return
        _started = True
    if EXTERNAL_HOST:
        _mode = "modbus-external"
    else:
        _mode = "modbus-loopback"
        if _server_thread is None or not _server_thread.is_alive():   # 服务端单例，避免端口冲突
            _server_thread = threading.Thread(target=_server_loop, daemon=True, name="modbus-tcp-server")
            _server_thread.start()
            time.sleep(0.3)          # 等待监听就绪


def push_values(raw: dict):
    """仿真值写入内置服务端寄存器（×10 定点数）。仅本机回路模式需要。"""
    if _disabled or not _addr_of:
        return
    with _lock:
        for key, addr in _addr_of.items():
            v = raw.get(key)
            if v is not None:
                _regs[addr] = max(0, min(65535, int(round(v * 10))))


def read_all() -> dict | None:
    """客户端经 Modbus TCP 读取全部寄存器，返回 {(设备, 指标): 物理值}；失败返回 None。"""
    global _failures, _mode, _last_error
    if _disabled or not _addr_of:
        return None
    host = EXTERNAL_HOST or SERVER_HOST
    port = EXTERNAL_PORT if EXTERNAL_HOST else SERVER_PORT
    cli = _Client(host, port)
    vals = cli.read_holding(0, _n_regs)
    cli._close()
    if vals is None:
        _failures += 1
        _last_error = f"读取失败 ×{_failures}"
        if _failures >= FAIL_RETRIES and _mode.startswith("modbus"):
            _mode = "modbus-degraded"   # 降级：用仿真值兜底，重试不停止
        return None
    _failures = 0
    if _mode == "modbus-degraded":
        _mode = "modbus-loopback" if not EXTERNAL_HOST else "modbus-external"
    out = {}
    for key, addr in _addr_of.items():
        out[key] = vals[addr] / 10.0
    return out


def status() -> dict:
    return {
        "mode": _mode if not _disabled else "sim",
        "endpoint": f"{EXTERNAL_HOST}:{EXTERNAL_PORT}" if EXTERNAL_HOST else f"{SERVER_HOST}:{SERVER_PORT}",
        "registers": _n_regs,
        "failures": _failures,
        "last_error": _last_error,
    }


def reset_for_test():
    """测试用：禁用协议层、关闭服务端监听并清空状态。"""
    global _started, _disabled, _addr_of, _regs, _mode, _failures, _server_thread, _srv_socket
    with _lock:
        _started = True           # 阻止 ensure_started 起线程
        _disabled = True
        _addr_of = {}
        _regs = []
        _mode = "sim"
        _failures = 0
    if _srv_socket:               # 关闭监听 → accept 抛 OSError → 服务线程退出
        try:
            _srv_socket.close()
        except OSError:
            pass
        _srv_socket = None
    _server_thread = None
