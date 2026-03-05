"""
线上 Bad Case 收集与回流模块
用于生产环境中收集用户负反馈，自动归因，定期回流到测试集。
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path

ROOT = Path(__file__).parent.parent


class FeedbackSignal(str, Enum):
    """用户反馈信号类型。"""
    THUMBS_DOWN = "thumbs_down"       # 用户点踩
    TRANSFER_HUMAN = "transfer_human"  # 转人工（隐式负反馈）
    REPEAT_QUERY = "repeat_query"      # 用户重复提问（隐式）
    EXPLICIT_COMPLAINT = "complaint"    # 明确投诉


class RootCause(str, Enum):
    """根因分类。"""
    RETRIEVAL_MISS = "retrieval_miss"           # 检索未命中
    RETRIEVAL_WRONG = "retrieval_wrong"         # 检索到错误文档
    KNOWLEDGE_GAP = "knowledge_gap"             # 知识库缺失
    PROMPT_ISSUE = "prompt_issue"               # Prompt 不当
    TOOL_PARAM_ERROR = "tool_param_error"       # 工具参数错误
    TOOL_SCHEMA_ISSUE = "tool_schema_issue"     # 工具 schema 定义问题
    MODEL_LIMITATION = "model_limitation"        # 模型能力上限
    CONTEXT_TOO_LONG = "context_too_long"       # 上下文过长截断
    UNKNOWN = "unknown"


@dataclass
class BadCase:
    """一条 bad case 记录。"""
    id: str
    timestamp: str
    user_input: str
    bot_reply: str
    signal: str                          # FeedbackSignal
    retrieved_chunks: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    conversation_history: list[dict] = field(default_factory=list)
    # 人工标注（review 后填入）
    root_cause: str = RootCause.UNKNOWN
    fix_action: str = ""                 # 修复建议
    added_to_test_set: bool = False      # 是否已回流到测试集
    reviewer: str = ""


class BadCaseCollector:
    """
    Bad case 收集器。
    生产中接入消息队列或数据库；这里用本地 JSONL 模拟。
    """

    def __init__(self, storage_path: str | None = None):
        self.storage_path = storage_path or str(
            ROOT / "reports" / "bad_cases.jsonl"
        )
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)

    def collect(
        self,
        user_input: str,
        bot_reply: str,
        signal: FeedbackSignal,
        retrieved_chunks: list[str] | None = None,
        tool_calls: list[dict] | None = None,
        conversation_history: list[dict] | None = None,
    ) -> BadCase:
        """收集一条 bad case。"""
        case = BadCase(
            id=f"bc_{int(time.time() * 1000)}",
            timestamp=datetime.now().isoformat(),
            user_input=user_input,
            bot_reply=bot_reply,
            signal=signal.value,
            retrieved_chunks=retrieved_chunks or [],
            tool_calls=tool_calls or [],
            conversation_history=conversation_history or [],
        )

        # 追加写入 JSONL
        with open(self.storage_path, "a") as f:
            f.write(json.dumps(asdict(case), ensure_ascii=False) + "\n")

        return case

    def load_all(self) -> list[BadCase]:
        """加载所有 bad cases。"""
        cases = []
        if not os.path.exists(self.storage_path):
            return cases
        with open(self.storage_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    cases.append(BadCase(**data))
        return cases

    def get_pending_review(self) -> list[BadCase]:
        """获取待人工复盘的 bad cases。"""
        return [
            c for c in self.load_all()
            if c.root_cause == RootCause.UNKNOWN
        ]

    def mark_reviewed(
        self,
        case_id: str,
        root_cause: RootCause,
        fix_action: str,
        reviewer: str,
    ):
        """人工复盘后标注根因和修复建议。"""
        cases = self.load_all()
        updated = False
        for case in cases:
            if case.id == case_id:
                case.root_cause = root_cause.value
                case.fix_action = fix_action
                case.reviewer = reviewer
                updated = True
                break

        if updated:
            # 重写整个文件（小规模数据可接受，大规模用数据库）
            with open(self.storage_path, "w") as f:
                for case in cases:
                    f.write(json.dumps(asdict(case), ensure_ascii=False) + "\n")


class TestSetBackflow:
    """
    Bad case 回流到测试集。
    根据根因类别，自动转换为对应评估维度的测试用例。
    """

    def __init__(self, datasets_dir: str | None = None):
        self.datasets_dir = Path(datasets_dir or str(ROOT / "datasets"))

    def backflow(self, case: BadCase) -> dict | None:
        """
        将一个 bad case 转换为测试用例并追加到对应数据集。
        返回生成的测试用例，None 表示不适合自动回流。
        """
        root_cause = case.root_cause

        if root_cause in (
            RootCause.RETRIEVAL_MISS,
            RootCause.RETRIEVAL_WRONG,
            RootCause.KNOWLEDGE_GAP,
            RootCause.PROMPT_ISSUE,
        ):
            return self._add_to_rag_tests(case)

        if root_cause in (
            RootCause.TOOL_PARAM_ERROR,
            RootCause.TOOL_SCHEMA_ISSUE,
        ):
            return self._add_to_tool_tests(case)

        return None  # UNKNOWN 和 MODEL_LIMITATION 需要人工处理

    def _add_to_rag_tests(self, case: BadCase) -> dict:
        """追加到 RAG 测试集。"""
        test_case = {
            "id": f"rag_backflow_{case.id}",
            "question": case.user_input,
            "ground_truth": f"[待人工填写正确答案] fix_action: {case.fix_action}",
            "source_doc": None,
            "source_section": None,
            "backflow_from": case.id,
            "backflow_signal": case.signal,
        }
        self._append_to_dataset("rag_tests.json", test_case)
        return test_case

    def _add_to_tool_tests(self, case: BadCase) -> dict:
        """追加到工具调用测试集。"""
        # 从 bad case 的工具调用记录中提取信息
        tool_call = case.tool_calls[0] if case.tool_calls else {}
        test_case = {
            "id": f"tool_backflow_{case.id}",
            "input": case.user_input,
            "context": {},
            "expected_tool": tool_call.get("name", "[待填写]"),
            "expected_params": tool_call.get("params", {}),
            "mock_tool_return": tool_call.get("result", {}),
            "expected_reply_contains": [],
            "expected_reply_not_contains": [],
            "backflow_from": case.id,
            "backflow_signal": case.signal,
        }
        self._append_to_dataset("tool_calling_tests.json", test_case)
        return test_case

    def _append_to_dataset(self, filename: str, test_case: dict):
        """追加测试用例到数据集文件。"""
        path = self.datasets_dir / filename
        if path.exists():
            with open(path) as f:
                data = json.load(f)
        else:
            data = []

        data.append(test_case)
        with open(path, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


def weekly_review_report(collector: BadCaseCollector) -> dict:
    """
    生成每周复盘报告。
    实际生产中可以定时任务执行 + 发送到 Slack/钉钉。
    """
    all_cases = collector.load_all()

    # 按根因分类统计
    cause_counts: dict[str, int] = {}
    for case in all_cases:
        cause_counts[case.root_cause] = cause_counts.get(case.root_cause, 0) + 1

    # 按信号分类统计
    signal_counts: dict[str, int] = {}
    for case in all_cases:
        signal_counts[case.signal] = signal_counts.get(case.signal, 0) + 1

    report = {
        "period": datetime.now().strftime("%Y-W%W"),
        "total_bad_cases": len(all_cases),
        "pending_review": len([c for c in all_cases if c.root_cause == RootCause.UNKNOWN]),
        "reviewed": len([c for c in all_cases if c.root_cause != RootCause.UNKNOWN]),
        "backflowed_to_tests": len([c for c in all_cases if c.added_to_test_set]),
        "by_root_cause": cause_counts,
        "by_signal": signal_counts,
        "top_issues": sorted(
            cause_counts.items(), key=lambda x: x[1], reverse=True
        )[:5],
    }

    print("\n=== 每周 Bad Case 复盘报告 ===")
    print(f"周期: {report['period']}")
    print(f"总数: {report['total_bad_cases']}")
    print(f"待复盘: {report['pending_review']}")
    print(f"已复盘: {report['reviewed']}")
    print(f"已回流测试集: {report['backflowed_to_tests']}")
    print(f"\nTop 根因:")
    for cause, count in report["top_issues"]:
        print(f"  {cause}: {count}")

    return report


# ── 使用示例 ────────────────────────────────────────────────

if __name__ == "__main__":
    collector = BadCaseCollector()

    # 模拟收集几条 bad case
    collector.collect(
        user_input="我上周在你们这买的手机壳怎么还没到",
        bot_reply="您好，请提供订单号以便查询。",
        signal=FeedbackSignal.THUMBS_DOWN,
        retrieved_chunks=["退换货政策第3条"],
        tool_calls=[],
    )

    collector.collect(
        user_input="帮我查订单 ABC123 的物流",
        bot_reply="您的订单正在配送中，预计明天到达。",
        signal=FeedbackSignal.TRANSFER_HUMAN,
        tool_calls=[
            {"name": "query_logistics", "params": {"tracking_number": "ABC123"},
             "result": {"error": "not found"}}
        ],
    )

    # 模拟人工复盘
    cases = collector.get_pending_review()
    if cases:
        collector.mark_reviewed(
            case_id=cases[0].id,
            root_cause=RootCause.RETRIEVAL_MISS,
            fix_action="检索未命中，需要优化 chunk 切割粒度",
            reviewer="张三",
        )

    # 回流到测试集
    backflow = TestSetBackflow()
    reviewed_cases = [c for c in collector.load_all() if c.root_cause != RootCause.UNKNOWN]
    for case in reviewed_cases:
        result = backflow.backflow(case)
        if result:
            print(f"已回流: {result['id']}")

    # 生成周报
    weekly_review_report(collector)
