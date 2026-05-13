import unittest

from customer_service_agent import CustomerServiceAgent


class CustomerServiceAgentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = CustomerServiceAgent()

    def test_refund_question_can_be_answered(self) -> None:
        result = self.agent.handle("我的订单还没发货，可以退款吗？")

        self.assertEqual(result["intent"], "refund")
        self.assertFalse(result["need_human"])
        self.assertIn("未发货", result["reply"])

    def test_high_risk_question_transfers_to_human(self) -> None:
        result = self.agent.handle("我要投诉并要求赔偿")

        self.assertTrue(result["need_human"])
        self.assertIn("高风险", result["risk_reason"])

    def test_unknown_question_transfers_to_human(self) -> None:
        result = self.agent.handle("你们公司明年的战略是什么？")

        self.assertEqual(result["intent"], "unknown")
        self.assertTrue(result["need_human"])


if __name__ == "__main__":
    unittest.main()
