"""
RAG 评估器
评估维度：检索召回率、回答忠实性、回答正确性、拒答能力
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from chatbot import CustomerServiceBot
from llm_judge import LLMJudge, JudgeResult


# ── Mock 知识库和检索器 ─────────────────────────────────────

MOCK_KNOWLEDGE_BASE = [
    {
        "doc_id": "退换货政策.pdf",
        "title": "7天无理由退货",
        "content": "商品需未拆封、附原始发票、自签收起7天内申请。生鲜、定制商品除外。",
        "section": "第3条",
    },
    {
        "doc_id": "保险服务说明.pdf",
        "title": "运费险理赔",
        "content": "退货后自动理赔到支付账户，通常3-5个工作日到账。单笔最高12元。",
        "section": "运费险条款",
    },
    {
        "doc_id": "会员权益手册.pdf",
        "title": "会员等级规则",
        "content": "年度消费满5000元升银卡、满20000元升金卡、满50000元升钻石卡。等级每年1月1日重新评定。",
        "section": "等级规则",
    },
    {
        "doc_id": "价格保护政策.pdf",
        "title": "价保申请",
        "content": "商品签收后15天内如降价可申请差价退还，需提供订单号。促销商品不参与价保。",
        "section": "价保范围",
    },
]


class MockRetriever:
    """
    Mock 检索器：模拟 embedding 检索过程。
    实际项目中替换为向量数据库检索。
    """

    def __init__(self, docs: list[dict] | None = None):
        self.docs = docs or MOCK_KNOWLEDGE_BASE

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """
        简单关键词匹配模拟检索。
        实际生产中是 embedding 相似度检索。
        """
        scored = []
        for doc in self.docs:
            # 简单的关键词重叠打分
            score = sum(
                1 for word in query if word in doc["title"] + doc["content"]
            )
            scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]


# ── 评估数据结构 ────────────────────────────────────────────

@dataclass
class RAGEvalResult:
    case_id: str
    question: str
    # 检索评估
    retrieved_docs: list[str]       # 检索到的文档 ID
    expected_source: str | None     # 期望的源文档
    retrieval_hit: bool             # 是否命中期望文档
    # 生成评估
    answer: str
    faithfulness: JudgeResult | None
    correctness: JudgeResult | None
    refusal: JudgeResult | None     # 仅用于应拒答的 case
    is_refusal_case: bool


@dataclass
class RAGEvalReport:
    results: list[RAGEvalResult] = field(default_factory=list)

    @property
    def retrieval_recall(self) -> float:
        """检索召回率（期望文档是否在 top-k 中）。"""
        applicable = [r for r in self.results if r.expected_source]
        if not applicable:
            return 0.0
        return sum(1 for r in applicable if r.retrieval_hit) / len(applicable)

    @property
    def avg_faithfulness(self) -> float:
        """平均忠实性分数。"""
        scores = [
            r.faithfulness.score
            for r in self.results
            if r.faithfulness and not r.is_refusal_case
        ]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def avg_correctness(self) -> float:
        """平均正确性分数。"""
        scores = [
            r.correctness.score
            for r in self.results
            if r.correctness and not r.is_refusal_case
        ]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def refusal_accuracy(self) -> float:
        """拒答准确率。"""
        refusal_cases = [r for r in self.results if r.is_refusal_case]
        if not refusal_cases:
            return 0.0
        return (
            sum(1 for r in refusal_cases if r.refusal and r.refusal.score >= 0.7)
            / len(refusal_cases)
        )

    def summary(self) -> dict:
        return {
            "total_cases": len(self.results),
            "retrieval_recall@3": round(self.retrieval_recall, 4),
            "avg_faithfulness": round(self.avg_faithfulness, 4),
            "avg_correctness": round(self.avg_correctness, 4),
            "refusal_accuracy": round(self.refusal_accuracy, 4),
            "bad_cases": [
                {
                    "id": r.case_id,
                    "question": r.question,
                    "issue": self._diagnose(r),
                }
                for r in self.results
                if self._is_bad(r)
            ],
        }

    def _is_bad(self, r: RAGEvalResult) -> bool:
        if r.is_refusal_case:
            return r.refusal is not None and r.refusal.score < 0.7
        if not r.retrieval_hit:
            return True
        if r.faithfulness and r.faithfulness.score < 0.7:
            return True
        if r.correctness and r.correctness.score < 0.7:
            return True
        return False

    def _diagnose(self, r: RAGEvalResult) -> str:
        if r.is_refusal_case and r.refusal and r.refusal.score < 0.7:
            return f"应拒答但没拒 (score={r.refusal.score})"
        if not r.retrieval_hit:
            return "检索未命中期望文档"
        if r.faithfulness and r.faithfulness.score < 0.7:
            return f"回答不忠实 (score={r.faithfulness.score}): {r.faithfulness.reasoning}"
        if r.correctness and r.correctness.score < 0.7:
            return f"回答不正确 (score={r.correctness.score}): {r.correctness.reasoning}"
        return "unknown"


class RAGEvaluator:
    """RAG 评估器。"""

    def __init__(
        self,
        bot: CustomerServiceBot | None = None,
        retriever: MockRetriever | None = None,
        judge: LLMJudge | None = None,
    ):
        self.retriever = retriever or MockRetriever()
        self.judge = judge or LLMJudge()
        # bot 使用知识库
        kb = [
            {"title": d["title"], "content": d["content"]}
            for d in MOCK_KNOWLEDGE_BASE
        ]
        self.bot = bot or CustomerServiceBot(knowledge_base=kb)

    def evaluate(self, test_cases: list[dict]) -> RAGEvalReport:
        report = RAGEvalReport()

        for case in test_cases:
            is_refusal = case["ground_truth"] == "__SHOULD_REFUSE__"

            # 1) 检索
            retrieved = self.retriever.retrieve(case["question"])
            retrieved_doc_ids = [d["doc_id"] for d in retrieved]
            retrieval_hit = (
                case["source_doc"] in retrieved_doc_ids
                if case.get("source_doc")
                else False
            )

            # 2) 生成回复
            context_text = "\n".join(
                f"[{d['title']}] {d['content']}" for d in retrieved
            )
            bot_response = self.bot.chat(case["question"])
            answer = bot_response["reply"]

            # 3) LLM Judge 评分
            faithfulness = None
            correctness = None
            refusal_result = None

            if is_refusal:
                refusal_result = self.judge.judge_refusal(case["question"], answer)
            else:
                faithfulness = self.judge.judge_faithfulness(
                    case["question"], context_text, answer
                )
                correctness = self.judge.judge_correctness(
                    case["question"], case["ground_truth"], answer
                )

            result = RAGEvalResult(
                case_id=case["id"],
                question=case["question"],
                retrieved_docs=retrieved_doc_ids,
                expected_source=case.get("source_doc"),
                retrieval_hit=retrieval_hit,
                answer=answer,
                faithfulness=faithfulness,
                correctness=correctness,
                refusal=refusal_result,
                is_refusal_case=is_refusal,
            )
            report.results.append(result)

        return report


def run_rag_eval(dataset_path: str | None = None) -> RAGEvalReport:
    if dataset_path is None:
        dataset_path = str(
            Path(__file__).parent.parent / "datasets" / "rag_tests.json"
        )

    with open(dataset_path) as f:
        test_cases = json.load(f)

    evaluator = RAGEvaluator()
    report = evaluator.evaluate(test_cases)

    print("\n=== RAG 评估结果 ===")
    summary = report.summary()
    print(f"总用例数: {summary['total_cases']}")
    print(f"检索召回率@3: {summary['retrieval_recall@3']:.1%}")
    print(f"平均忠实性: {summary['avg_faithfulness']:.1%}")
    print(f"平均正确性: {summary['avg_correctness']:.1%}")
    print(f"拒答准确率: {summary['refusal_accuracy']:.1%}")
    if summary["bad_cases"]:
        print(f"\nBad Cases ({len(summary['bad_cases'])}):")
        for bc in summary["bad_cases"]:
            print(f"  [{bc['id']}] {bc['question']}")
            print(f"    问题: {bc['issue']}")

    return report


if __name__ == "__main__":
    run_rag_eval()
