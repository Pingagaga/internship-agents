"""待補件清單的離線回歸測試，不需 Gemini。"""
import unittest
from common.contracts import Confidence, FinalItem, FinalReport, Verdict
from module_c_io.render import report_render
from stubs import fakes


class TestMissingFields(unittest.TestCase):
    def render_section(self, docs=(), fields=()):
        # 使用 F 的正式共用介面，而不是修改案件資料或重做裁決。
        self.assertIn("missing_fields", FinalReport.model_fields)
        report = FinalReport(
            case_id="S2", overall=Verdict.INSUFFICIENT, items=[],
            missing_docs=list(docs), missing_fields=list(fields),
        )
        md = report_render(report, fakes.load_case("S2"))
        return md.split("## 待補件清單", 1)[1].split("## 需人工確認", 1)[0]

    def test_fields_only(self):
        section = self.render_section(fields=["credits", "hours", "days_per_week"])
        self.assertNotIn("無", section)
        self.assertIn("- 缺少資料：實習學分、實習總時數、每週實習天數", section)
        self.assertNotIn("credits", section)

    def test_docs_only(self):
        section = self.render_section(docs=["CONTRACT", "INSURANCE_PROOF"])
        self.assertIn("- 缺少文件：實習合約、投保證明", section)
        self.assertNotIn("無", section)

    def test_both_and_duplicates(self):
        section = self.render_section(
            docs=["CONTRACT", "CONTRACT"],
            fields=["grade", "hours_per_day", "grade", "hours_per_week", "employment"],
        )
        self.assertIn("- 缺少文件：實習合約", section)
        self.assertIn("- 缺少資料：年級、每日實習時數、每週實習時數、契約類型", section)
        self.assertEqual(section.count("年級"), 1)
        self.assertEqual(section.count("實習合約"), 1)

    def test_neither(self):
        section = self.render_section()
        self.assertEqual(section.strip(), "無")

    def test_unknown_not_dropped(self):
        section = self.render_section(fields=["future_field"])
        self.assertIn("其他欄位", section)
        self.assertIn("請確認", section)

    def test_prefixed_fields(self):
        section = self.render_section(fields=["student.grade", "internship.hours", "hours"])
        self.assertIn("- 缺少資料：年級、實習總時數", section)
        self.assertEqual(section.count("實習總時數"), 1)

    def test_reason_translation_keeps_original(self):
        reason = "缺少資料：credits、hours、days_per_week、hours_per_week；creditss 不改"
        item = FinalItem(
            item_id="R_HOURS_PER_CREDIT", verdict=Verdict.INSUFFICIENT,
            confidence=Confidence.HIGH, cites=[], reason=reason,
        )
        report = FinalReport(
            case_id="S2", overall=Verdict.INSUFFICIENT, items=[item],
            missing_fields=["credits", "hours", "days_per_week", "hours_per_week"],
        )
        md = report_render(report, fakes.load_case("S2"))
        self.assertIn("缺少資料：實習學分、實習總時數、每週實習天數、每週實習時數；creditss 不改", md)
        self.assertEqual(report.items[0].reason, reason)

    def test_human_review_reason_translation(self):
        item = FinalItem(
            item_id="R_HOURS_PER_TERM", verdict=Verdict.DISPUTED,
            confidence=Confidence.LOW, cites=[],
            reason="缺少欄位 internship.hours；引用條號待確認",
        )
        report = FinalReport(
            case_id="S2", overall=Verdict.DISPUTED, items=[item],
            missing_fields=["hours"], human_review_items=[item.item_id],
        )
        md = report_render(report, fakes.load_case("S2"))
        self.assertIn("需要確認：缺少欄位 實習總時數；引用條號待確認", md)
        self.assertNotIn("internship.hours", md)


if __name__ == "__main__":
    unittest.main()
