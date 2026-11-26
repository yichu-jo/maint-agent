# -*- coding: utf-8 -*-
import unittest

from steps import build_step, extract_current_step


class StepExtractTests(unittest.TestCase):
    def test_picks_marked_step_and_drops_background(self):
        reply = (
            "师傅，X03 就是伺服过载（跟 431/432 是一类），手册和咱们厂的历史记录里，"
            "这类故障十有八九是接线或线缆的问题，先别急着换大件。\n\n"
            "咱们按由简到繁来，先做第一步：\n\n"
            "**第 1 步：断电、验电后，打开电柜，看 X 轴伺服动力线的接线端子有没有松动、发黑氧化。**\n\n"
            "- 如果端子发黑有氧化层，用砂纸打磨后重新紧固。\n"
            "- 如果端子紧固且无氧化，告诉我一声，我们走下一步。"
        )
        result = extract_current_step(reply)
        self.assertTrue(result["has_step"])
        self.assertIn("第 1 步", result["text"])
        self.assertIn("断电、验电", result["text"])
        self.assertIn("砂纸打磨", result["text"])
        self.assertNotIn("先别急着换大件", result["text"])

    def test_risk_warning_is_spoken_before_step(self):
        reply = (
            "⚠️ 先说一句要紧的：**别反复上电试机**，容易把小毛病拖成烧驱动器。"
            "下面每一步都要先断电、验电再动手。\n\n"
            "**第 1 步：打开电柜检查 X 轴伺服动力线端子。**"
        )
        result = extract_current_step(reply)
        self.assertTrue(result["has_step"])
        self.assertIn("别反复上电试机", result["warning"])
        self.assertTrue(result["text"].startswith("注意，"))
        self.assertIn("第 1 步", result["text"])

    def test_lead_in_sentence_is_not_mistaken_for_step(self):
        reply = (
            "咱们按由简到繁来，先做第一步：\n\n"
            "先打开润滑油箱，看油位是不是低于下限刻度线。"
        )
        result = extract_current_step(reply)
        self.assertFalse(result["has_step"])
        self.assertIn("润滑油箱", result["text"])

    def test_fallback_uses_action_paragraph(self):
        reply = (
            "506 是润滑系统压力异常报警。\n\n"
            "请先打开润滑油箱，看油位是不是低于下限刻度线。"
        )
        result = extract_current_step(reply)
        self.assertFalse(result["has_step"])
        self.assertIn("润滑油箱", result["text"])
        self.assertNotIn("506 是润滑系统", result["text"])

    def test_empty_reply(self):
        result = extract_current_step("")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["has_step"])

    def test_markdown_and_symbols_are_stripped(self):
        reply = "**第 2 步：** 检查 `X03` 报警对应的伺服驱动器指示灯。"
        result = extract_current_step(reply)
        self.assertNotIn("**", result["text"])
        self.assertNotIn("`", result["text"])
        self.assertIn("伺服驱动器", result["text"])

    def test_very_long_reply_is_truncated(self):
        reply = "**第 1 步：** " + ("检查端子并记录结果，" * 60)
        result = extract_current_step(reply)
        self.assertLessEqual(len(result["text"]), 401)

    def test_step_without_number_marker(self):
        reply = (
            "先确认设备已经断电并挂牌上锁，"
            "然后打开电柜检查伺服驱动器。\n\n"
            "补充：注意观察驱动器上的红灯是否闪烁。"
        )
        result = extract_current_step(reply)
        self.assertIn("断电并挂牌", result["text"])

    def test_heading_style_step_body_is_spoken(self):
        """智能体把步骤写成"### 第一步"小标题、正文另起一段时，正文必须播出来。"""
        reply = (
            "先说一句要紧的：别反复上电试机。过载报警状态下硬试，"
            "可能把小问题烧成驱动器或电机损坏。\n\n"
            "---\n\n"
            "### 第一步（现在只做这一步）\n\n"
            "断电、验电，然后打开电柜，看 X 轴伺服动力线的接线端子。\n\n"
            "具体看两点：\n"
            "1. 端子有没有松动（用手轻推一下，看能不能晃动）；\n"
            "2. 端子有没有发黑、发绿、氧化的痕迹。\n\n"
            "> 注意：必须先断总电，再用验电笔确认没电再动手。\n\n"
            "---\n\n"
            "为什么先查这个：这条排在最前面，成本低、风险低。"
        )
        result = extract_current_step(reply)
        self.assertTrue(result["has_step"])
        self.assertIn("第一步", result["text"])
        self.assertIn("断电、验电", result["text"])
        self.assertIn("打开电柜", result["text"])
        self.assertIn("端子有没有松动", result["text"])
        self.assertIn("发黑", result["text"])
        self.assertIn("别反复上电试机", result["warning"])
        self.assertTrue(result["text"].startswith("先说一句要紧的"))
        self.assertNotIn("为什么先查这个", result["text"])
        self.assertNotIn("；；", result["text"])

    def test_structured_step_wins_over_text_parsing(self):
        reply = "师傅，X03 是伺服过载，先别急着换大件。"
        result = build_step(reply, {
            "current_step": "**断电、验电**后打开电柜，看 X 轴伺服动力线端子。",
            "risk_reminder": "必须先断总电并用验电笔确认没电再动手。",
        })
        self.assertTrue(result["has_step"])
        self.assertTrue(result["text"].startswith("必须先断总电"))
        self.assertIn("断电、验电", result["text"])
        self.assertNotIn("**", result["text"])
        self.assertNotIn("先别急着换大件", result["text"])

    def test_structured_no_risk_still_keeps_warning_from_reply(self):
        reply = (
            "先说一句要紧的：别反复上电试机，容易烧驱动器。\n\n"
            "第 1 步：打开电柜检查端子。"
        )
        result = build_step(reply, {"current_step": "打开电柜检查端子。", "risk_reminder": "无"})
        self.assertIn("别反复上电试机", result["text"])
        self.assertTrue(result["text"].startswith("先说一句要紧的"))

    def test_blank_structured_step_falls_back_to_text_parsing(self):
        reply = "**第 1 步：打开电柜检查端子。**"
        for structured in (None, {}, {"current_step": "  ", "risk_reminder": "无"}):
            with self.subTest(structured=structured):
                result = build_step(reply, structured)
                self.assertIn("第 1 步", result["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
