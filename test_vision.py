# -*- coding: utf-8 -*-
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import vision
import webapp
import store


class FakeCompletions:
    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.analyzer.error:
            raise self.analyzer.error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=self.analyzer.content, refusal=None))])


class FakeVisionClient:
    def __init__(self, analyzer):
        self.chat = SimpleNamespace(completions=FakeCompletions(analyzer))


class FakeAnalyzer:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.client = FakeVisionClient(self)
        self.model = "fake-vision"

    @property
    def configured(self):
        return True

    def status(self):
        return {"configured": True, "model": self.model, "max_upload_mb": 6}

    def analyze(self, data_url):
        if self.error:
            raise self.error
        result = vision.normalize_result(vision._parse_model_json(self.content))
        result["model"] = self.model
        return result


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.png = self.make_png()
        webapp.vision_analyzer = FakeAnalyzer(content=json.dumps({
            "status": "ok",
            "device": "VMC850",
            "device_confidence": "medium",
            "alarm_codes": [{"code": "x03", "confidence": "high"}],
            "visible_phenomena": [{
                "type": "oil_leakage", "label": "渗油", "location": "主轴下方",
                "description": "外壳表面有油迹", "confidence": "low",
            }],
            "uncertainties": ["请核对报警码最后一位"],
        }, ensure_ascii=False))
        self.client = webapp.app.test_client()
        with self.client.session_transaction() as sess:
            sess["auth"] = True
            sess["sid"] = "vision-test"

    @staticmethod
    def make_png(width=80, height=60):
        output = io.BytesIO()
        Image.new("RGB", (width, height), "white").save(output, format="PNG")
        return output.getvalue()

    def test_normalize_is_editable_and_ignores_root_cause(self):
        result = vision.normalize_result({
            "status": "ok",
            "device": "VMC850",
            "device_confidence": "unknown",
            "alarm_codes": [
                {"code": "x03", "confidence": "high"},
                {"code": "X03", "confidence": "low"},
                {"code": "O43", "confidence": "low"},
            ],
            "visible_phenomena": [
                {"type": "oil_leakage", "label": "渗油", "location": "主轴下方", "confidence": "low"},
                {"type": "damage", "label": "防护门破损", "location": "左侧", "confidence": "medium"},
            ],
            "uncertainties": ["O 与 0 需要核对"],
            "root_cause": "不得进入结果",
        })
        self.assertEqual([item["code"] for item in result["alarm_codes"]], ["X03", "O43"])
        self.assertEqual(result["device_confidence"], "low")
        self.assertEqual(result["visible_phenomena"][0]["label"], "疑似渗油")
        self.assertEqual(result["visible_phenomena"][1]["label"], "疑似破损")
        self.assertTrue(result["needs_user_confirm"])
        self.assertNotIn("root_cause", result)
        self.assertNotIn("不得进入结果", json.dumps(result, ensure_ascii=False))

    def test_code_hints_flag_near_and_unknown_codes_without_rewriting(self):
        """码表核对只给提示：识别码原样保留，绝不自动改写。"""
        result = vision.normalize_result({
            "status": "ok",
            "alarm_codes": [
                {"code": "4B1", "confidence": "high"},
                {"code": "SP4043", "confidence": "medium"},
                {"code": "X03", "confidence": "high"},
            ],
        })
        self.assertEqual([item["code"] for item in result["alarm_codes"]], ["4B1", "SP4043", "X03"])
        hints = result["code_hints"]
        self.assertEqual(len(hints), 2)
        self.assertIn("4B1", hints[0])
        self.assertIn("431", hints[0])
        self.assertIn("只差一个字符", hints[0])
        self.assertIn("SP4043", hints[1])
        self.assertIn("不在本厂报警码表内", hints[1])
        self.assertNotIn("X03", " ".join(hints))

    def test_code_hints_empty_when_every_code_is_known(self):
        result = vision.normalize_result({
            "status": "ok",
            "alarm_codes": [{"code": "506"}, {"code": "507"}],
        })
        self.assertEqual(result["code_hints"], [])

    def test_manual_fallback_carries_empty_code_hints(self):
        result = vision.normalize_result({"status": "unclear"})
        self.assertEqual(result["code_hints"], [])

    def test_single_confusion_misread_is_near_hint(self):
        result = vision.normalize_result({
            "status": "ok",
            "alarm_codes": [{"code": "5O6"}],
        })
        hints = result["code_hints"]
        self.assertEqual(len(hints), 1)
        self.assertIn("506", hints[0])
        self.assertIn("只差一个字符", hints[0])

    def test_confusion_tier_flags_multi_position_misreads(self):
        """多位易混误读（距离 2）也点名码表码与易混位。"""
        result = vision.normalize_result({
            "status": "ok",
            "alarm_codes": [{"code": "SO6"}, {"code": "4B7"}],
        })
        hints = result["code_hints"]
        self.assertEqual(len(hints), 2)
        self.assertIn("506", hints[0])
        self.assertIn("高度相似", hints[0])
        self.assertIn("第 1 位 S 与 5 易混", hints[0])
        self.assertIn("第 2 位 O 与 0 易混", hints[0])
        self.assertIn("431", hints[1])
        self.assertIn("第 2 位 B 与 3 易混", hints[1])
        self.assertIn("第 3 位 7 与 1 易混", hints[1])

    def test_unknown_code_with_confusable_chars_gets_position_notes(self):
        result = vision.normalize_result({
            "status": "ok",
            "alarm_codes": [{"code": "SP9043"}],
        })
        hints = result["code_hints"]
        self.assertEqual(len(hints), 1)
        self.assertIn("不在本厂报警码表内", hints[0])
        self.assertIn("第 3 位 9 与 0 易混", hints[0])

    def test_plain_unknown_code_gets_simple_message(self):
        result = vision.normalize_result({
            "status": "ok",
            "alarm_codes": [{"code": "TY"}],
        })
        self.assertEqual(
            result["code_hints"],
            ["TY 不在本厂报警码表内，无法核对，请按屏幕原样确认"],
        )

    def test_hint_list_is_capped(self):
        result = vision.normalize_result({
            "status": "ok",
            "alarm_codes": [{"code": f"T{i}X"} for i in range(13)],
        })
        hints = result["code_hints"]
        self.assertEqual(len(hints), 13)
        self.assertIn("另有 1 个报警码未列出", hints[-1])

    def test_unclear_and_irrelevant_require_manual_entry(self):
        for status in ("unclear", "irrelevant"):
            with self.subTest(status=status):
                result = vision.normalize_result({
                    "status": status,
                    "alarm_codes": [{"code": "X03"}],
                    "visible_phenomena": [{"type": "damage", "label": "破损"}],
                })
                self.assertEqual(result["status"], "manual")
                self.assertEqual(result["alarm_codes"], [])
                self.assertEqual(result["visible_phenomena"], [])

    def test_invalid_model_json_is_rejected(self):
        for content in ("not json", "```json\n[]\n```", "{\"status\": 123}"):
            with self.subTest(content=content):
                with self.assertRaises(vision.VisionError):
                    payload = vision._parse_model_json(content)
                    vision.normalize_result(payload)

    def test_image_is_resized_and_reencoded(self):
        data_url = vision.prepare_image(self.make_png(2400, 1200))
        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))
        import base64
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.size, (1600, 800))

    def test_fake_image_is_rejected(self):
        with self.assertRaises(vision.VisionError):
            vision.prepare_image(b"<html>not an image</html>")

    def test_oversize_image_is_rejected(self):
        with self.assertRaises(vision.VisionError) as caught:
            vision.prepare_image(b"x" * (vision.MAX_IMAGE_BYTES + 1))
        self.assertEqual(caught.exception.status_code, 413)

    def test_analyzer_uses_image_message_and_model(self):
        analyzer = vision.VisionAnalyzer(api_key="secret", model="fake-vision")
        client = FakeVisionClient(FakeAnalyzer(content=json.dumps({"status": "unclear"})))
        analyzer.client = client
        analyzer.analyze("data:image/jpeg;base64,dGVzdA==")
        request = client.chat.completions.requests[0]
        self.assertEqual(request["model"], "fake-vision")
        self.assertEqual(request["messages"][0]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,dGVzdA==")
        self.assertIn("不得推断", request["messages"][0]["content"][1]["text"])

    def test_endpoint_has_no_chat_or_business_writes(self):
        before_orders = store.list_workorders()
        before_parts = store.list_conv_parts()
        pending = webapp.DATA_DIR / "pending_kg_review.jsonl"
        before_pending = pending.read_bytes() if pending.exists() else None
        with patch.object(webapp, "get_agent", side_effect=AssertionError("vision must not create an agent")):
            response = self.client.post("/api/vision/analyze", data={
                "file": (io.BytesIO(self.png), "alarm.png"),
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["alarm_codes"][0]["code"], "X03")
        self.assertTrue(result["needs_user_confirm"])
        self.assertNotIn("root_cause", result)
        self.assertEqual(before_orders, store.list_workorders())
        self.assertEqual(before_parts, store.list_conv_parts())
        self.assertEqual(before_pending, pending.read_bytes() if pending.exists() else None)

    def test_endpoint_rejects_missing_and_fake_files(self):
        self.assertEqual(self.client.post("/api/vision/analyze").status_code, 400)
        response = self.client.post("/api/vision/analyze", data={
            "file": (io.BytesIO(b"<html>bad</html>"), "fake.png"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertIn("图片", response.get_json()["error"])

    def test_endpoint_requires_login(self):
        webapp.app.test_client().get("/api/vision/status")
        response = webapp.app.test_client().post("/api/vision/analyze")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith("/login"))

    def test_unconfigured_service_has_manual_fallback_error(self):
        webapp.vision_analyzer = vision.VisionAnalyzer(api_key="", model="")
        response = self.client.post("/api/vision/analyze", data={
            "file": (io.BytesIO(self.png), "alarm.png"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 503)
        self.assertIn("手工填写", response.get_json()["error"])

    def test_upstream_error_does_not_leak_details(self):
        webapp.vision_analyzer = vision.VisionAnalyzer(api_key="secret", model="fake-vision")
        webapp.vision_analyzer.client = FakeVisionClient(FakeAnalyzer(content="", error=RuntimeError("secret provider response")))
        response = self.client.post("/api/vision/analyze", data={
            "file": (io.BytesIO(self.png), "alarm.png"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret", response.get_data(as_text=True))
        self.assertIn("手工填写", response.get_json()["error"])

    def test_oversize_request_is_stopped_before_analysis(self):
        response = self.client.post("/api/vision/analyze", data={
            "file": (io.BytesIO(b"x" * (vision.MAX_REQUEST_BYTES + 1)), "large.jpg"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 413)

    def test_real_cnc_screen_payload_preserves_codes_and_uncertainties(self):
        """实拍屏多码混出（100/750/5136）回归：原样保留识别码并给出近似/易混提示。"""
        raw_payload = {
            "status": "ok",
            "note": "报警信息清晰，但屏幕右下角存在不明深色痕迹。",
            "device": "",
            "device_confidence": "low",
            "alarm_codes": [
                {"code": "100", "confidence": "high"},
                {"code": "750", "confidence": "high"},
                {"code": "5136", "confidence": "high"},
            ],
            "visible_phenomena": [{
                "type": "other",
                "label": "疑似屏幕表面不明痕迹",
                "location": "屏幕右下角，软键区域上方",
                "description": "存在一块不规则的深色痕迹，疑似污渍、水渍或屏幕玻璃破损。",
                "confidence": "medium",
            }],
            "uncertainties": ["屏幕右下角深色痕迹的具体性质无法仅凭照片确定。"],
        }
        res = vision.normalize_result(raw_payload)
        self.assertEqual([c["code"] for c in res["alarm_codes"]], ["100", "750", "5136"])
        self.assertTrue(res["needs_user_confirm"])
        hints_joined = "\n".join(res["code_hints"])
        self.assertIn("750", hints_joined)
        self.assertIn("751/752", hints_joined)
        self.assertIn("100", hints_joined)
        self.assertIn("5136", hints_joined)
        self.assertEqual(res["visible_phenomena"][0]["label"], "疑似屏幕表面不明痕迹")


if __name__ == "__main__":
    unittest.main(verbosity=2)
