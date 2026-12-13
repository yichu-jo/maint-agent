# -*- coding: utf-8 -*-
"""用户体系测试：账号创建 / 密码哈希校验 / 角色播种 / secret_key 持久化。"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import auth


class AuthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._old_db = auth.USERS_DB
        cls._old_sk = auth.SECRET_KEY_FILE
        cls._old_conn = auth._conn
        auth._conn = None
        auth.USERS_DB = Path(cls._tmpdir.name) / "users.db"
        auth.SECRET_KEY_FILE = Path(cls._tmpdir.name) / ".secret_key"

    @classmethod
    def tearDownClass(cls):
        if auth._conn is not None:
            auth._conn.close()
        auth._conn = cls._old_conn
        auth.USERS_DB = cls._old_db
        auth.SECRET_KEY_FILE = cls._old_sk
        cls._tmpdir.cleanup()

    def setUp(self):
        auth.reset_for_test()
        auth.ensure_seed()

    def test_seed_accounts(self):
        admin = auth.verify_user("admin", "admin123")
        worker = auth.verify_user("worker", "worker123")
        self.assertEqual(admin["role"], "admin")
        self.assertEqual(worker["role"], "worker")

    def test_verify_rejects_wrong_password(self):
        self.assertIsNone(auth.verify_user("admin", "wrong-pass"))
        self.assertIsNone(auth.verify_user("nobody", "x"))

    def test_password_not_stored_plain(self):
        with auth._lock:
            row = auth._connect().execute(
                "SELECT pw_hash FROM users WHERE username='admin'").fetchone()
        self.assertNotIn("admin123", row[0])   # 库里只有哈希
        self.assertTrue(row[0].startswith(("pbkdf2:", "scrypt:")))  # werkzeug 标准哈希格式

    def test_create_user_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            auth.create_user("admin", "another123")
        u = auth.create_user("li_shifu", "li123456", "worker", "李师傅")
        self.assertEqual(u["role"], "worker")
        got = auth.verify_user("li_shifu", "li123456")
        self.assertEqual(got["display_name"], "李师傅")

    def test_create_user_validation(self):
        with self.assertRaises(ValueError):
            auth.create_user("x", "123")          # 密码过短
        with self.assertRaises(ValueError):
            auth.create_user("y", "123456", "boss")  # 角色非法

    def test_seed_idempotent(self):
        auth.ensure_seed()   # 二次播种不重复
        with auth._lock:
            n = auth._connect().execute("SELECT COUNT(*) FROM users").fetchone()[0]
        self.assertEqual(n, 2)

    def test_secret_key_stable(self):
        k1 = auth.load_secret_key()
        k2 = auth.load_secret_key()
        self.assertEqual(k1, k2)
        self.assertGreaterEqual(len(k1), 32)

    def test_post_login_reaches_handler(self):
        """回归：POST /login 不得被 access_gate 拦截（曾因按 endpoint 放行漏掉 login_submit）。"""
        import webapp
        c = webapp.app.test_client()
        ok = c.post("/login", data={"username": "admin", "password": "admin123"})
        self.assertEqual(ok.status_code, 302)
        self.assertEqual(ok.headers.get("Location"), "/")          # 成功进首页
        bad = c.post("/login", data={"username": "admin", "password": "wrong"})
        self.assertEqual(bad.status_code, 302)
        self.assertEqual(bad.headers.get("Location"), "/login?err=1")  # 失败带错误标记
        home = c.get("/dashboard")                                     # 登录后能进业务页（不启动传感线程）
        self.assertEqual(home.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
