from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class KnowledgeItem:
    intent: str
    question: str
    answer: str
    keywords: List[str]


KNOWLEDGE_BASE: List[KnowledgeItem] = [
    KnowledgeItem(
        intent="refund",
        question="用户申请退款",
        answer=(
            "若订单未发货，可直接申请全额退款；若订单已发货，需要用户拒收或退回商品后再退款。"
            "退款通常会在 1-3 个工作日原路退回。"
        ),
        keywords=["退款", "退钱", "取消订单", "退货", "原路退回", "未发货"],
    ),
    KnowledgeItem(
        intent="logistics",
        question="用户查询物流",
        answer=(
            "请用户提供订单号。系统会根据订单号查询物流状态。"
            "若物流超过 48 小时未更新，可提交物流异常工单。"
        ),
        keywords=["物流", "快递", "发货", "订单号", "配送", "没收到"],
    ),
    KnowledgeItem(
        intent="invoice",
        question="用户申请发票",
        answer=(
            "用户可在订单详情页申请电子发票，填写抬头、税号和邮箱后，"
            "系统通常会在 24 小时内发送到邮箱。"
        ),
        keywords=["发票", "抬头", "税号", "电子票", "开票"],
    ),
    KnowledgeItem(
        intent="account",
        question="账号无法登录",
        answer=(
            "请用户先确认手机号、验证码或密码是否正确。若仍无法登录，可尝试重置密码；"
            "如果账号被冻结，需要转人工核验身份。"
        ),
        keywords=["登录", "账号", "密码", "验证码", "冻结", "无法登录"],
    ),
    KnowledgeItem(
        intent="membership",
        question="会员权益说明",
        answer="会员可享受专属折扣、积分加倍、生日券和优先客服等权益。具体权益以会员中心页面展示为准。",
        keywords=["会员", "权益", "积分", "折扣", "生日券"],
    ),
]


class IntentAgent:
    """Classifies the customer question into a support intent."""

    def classify(self, user_message: str) -> str:
        scores: Dict[str, int] = {}

        for item in KNOWLEDGE_BASE:
            keyword_hits = sum(1 for keyword in item.keywords if keyword in user_message)
            scores[item.intent] = scores.get(item.intent, 0) + keyword_hits

        if not scores or max(scores.values()) == 0:
            return "unknown"

        return max(scores, key=scores.get)


class RetrievalAgent:
    """Retrieves the most relevant knowledge base entries."""

    def retrieve(self, user_message: str, intent: str) -> Tuple[List[KnowledgeItem], float]:
        candidates: List[Tuple[KnowledgeItem, int]] = []

        for item in KNOWLEDGE_BASE:
            keyword_hits = sum(1 for keyword in item.keywords if keyword in user_message)
            intent_bonus = 2 if item.intent == intent and intent != "unknown" else 0
            score = keyword_hits + intent_bonus

            if score > 0:
                candidates.append((item, score))

        candidates.sort(key=lambda candidate: candidate[1], reverse=True)

        if not candidates:
            return [], 0.0

        top_score = candidates[0][1]
        confidence = min(top_score / 5, 1.0)
        return [item for item, _ in candidates[:3]], confidence


class AnswerAgent:
    """Generates a customer-facing response from retrieved knowledge."""

    def generate(self, docs: List[KnowledgeItem]) -> str:
        if not docs:
            return "抱歉，这个问题我暂时没有找到准确答案，我会帮您转接人工客服进一步处理。"

        return (
            "您好，关于您咨询的问题，我为您查询到以下处理方式：\n\n"
            f"{docs[0].answer}\n\n"
            "如果您方便的话，也可以补充订单号、手机号后四位或相关截图，我可以继续帮您定位具体情况。"
        )


class RiskControlAgent:
    """Decides whether the conversation should be transferred to a human."""

    HIGH_RISK_WORDS = ["投诉", "起诉", "律师", "赔偿", "大额", "曝光", "监管", "消协"]

    def check(self, user_message: str, confidence: float) -> Dict[str, object]:
        has_risk = any(word in user_message for word in self.HIGH_RISK_WORDS)

        if has_risk:
            return {
                "pass": False,
                "reason": "用户问题包含投诉、法律、赔偿或高风险关键词，建议转人工。",
            }

        if confidence < 0.4:
            return {
                "pass": False,
                "reason": "知识库匹配置信度较低，建议转人工。",
            }

        return {
            "pass": True,
            "reason": "问题命中知识库，风险可控。",
        }


class CustomerServiceAgent:
    def __init__(self) -> None:
        self.intent_agent = IntentAgent()
        self.retrieval_agent = RetrievalAgent()
        self.answer_agent = AnswerAgent()
        self.risk_agent = RiskControlAgent()

    def handle(self, user_message: str) -> Dict[str, object]:
        intent = self.intent_agent.classify(user_message)
        docs, confidence = self.retrieval_agent.retrieve(user_message, intent)
        risk_result = self.risk_agent.check(user_message, confidence)

        if not risk_result["pass"]:
            reply = "您好，您的问题需要人工客服进一步核实。我已经整理好您的问题背景，会为您转接人工处理。"
            need_human = True
        else:
            reply = self.answer_agent.generate(docs)
            need_human = False

        return {
            "intent": intent,
            "confidence": round(confidence, 2),
            "need_human": need_human,
            "reply": reply,
            "risk_reason": risk_result["reason"],
            "matched_docs": [doc.question for doc in docs],
        }


def main() -> None:
    agent = CustomerServiceAgent()
    print("客服知识库 Agent 已启动，输入 exit 退出。")

    while True:
        user_message = input("\n用户：").strip()

        if user_message.lower() == "exit":
            break

        result = agent.handle(user_message)

        print("\nAgent 回复：")
        print(result["reply"])
        print("\n系统信息：")
        print(f"意图分类：{result['intent']}")
        print(f"置信度：{result['confidence']}")
        print(f"是否转人工：{result['need_human']}")
        print(f"风险判断：{result['risk_reason']}")
        print(f"命中文档：{result['matched_docs']}")


if __name__ == "__main__":
    main()
