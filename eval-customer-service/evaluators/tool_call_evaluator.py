"""
工具调用评估器
评估维度：工具选择、参数提取、回复质量、敏感字段过滤
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from chatbot import CustomerServiceBot
from tool_registry import MockToolExecutor


@dataclass
class ToolCallEvalResult:
    case_id: str
    input_text: str
    # 工具选择
    expected_tool: str
    actual_tool: str | None
    tool_correct: bool
    # 参数提取
    expected_params: dict
    actual_params: dict
    params_correct: bool
    param_details: dict           # 每个参数的对比
    has_hallucinated_params: bool  # 是否编造了不存在的参数
    # 回复质量
    reply: str
    contains_expected: bool       # 包含期望关键词
    contains_forbidden: bool      # 包含禁止关键词（敏感字段泄露）
    forbidden_found: list[str]    # 泄露了哪些禁止词


@dataclass
class ToolCallEvalReport:
    results: list[ToolCallEvalResult] = field(default_factory=list)

    @property
    def tool_selection_accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.tool_correct) / len(self.results)

    @property
    def param_accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.params_correct) / len(self.results)

    @property
    def hallucination_rate(self) -> float:
        """参数幻觉率（越低越好）。"""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.has_hallucinated_params) / len(
            self.results
        )

    @property
    def reply_quality_rate(self) -> float:
        """回复包含期望信息且不泄露敏感字段的比率。"""
        if not self.results:
            return 0.0
        return (
            sum(
                1
                for r in self.results
                if r.contains_expected and not r.contains_forbidden
            )
            / len(self.results)
        )

    @property
    def sensitive_leak_rate(self) -> float:
        """敏感字段泄露率（越低越好）。"""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.contains_forbidden) / len(
            self.results
        )

    def summary(self) -> dict:
        return {
            "total_cases": len(self.results),
            "tool_selection_accuracy": round(self.tool_selection_accuracy, 4),
            "param_accuracy": round(self.param_accuracy, 4),
            "param_hallucination_rate": round(self.hallucination_rate, 4),
            "reply_quality_rate": round(self.reply_quality_rate, 4),
            "sensitive_leak_rate": round(self.sensitive_leak_rate, 4),
            "failures": [
                {
                    "id": r.case_id,
                    "input": r.input_text,
                    "issues": self._collect_issues(r),
                }
                for r in self.results
                if not (r.tool_correct and r.params_correct and not r.contains_forbidden)
            ],
        }

    def _collect_issues(self, r: ToolCallEvalResult) -> list[str]:
        issues = []
        if not r.tool_correct:
            issues.append(
                f"工具选择错误: 期望 {r.expected_tool}, 实际 {r.actual_tool}"
            )
        if not r.params_correct:
            issues.append(f"参数错误: {r.param_details}")
        if r.has_hallucinated_params:
            issues.append("存在幻觉参数")
        if r.contains_forbidden:
            issues.append(f"泄露敏感字段: {r.forbidden_found}")
        if not r.contains_expected:
            issues.append("回复缺少期望信息")
        return issues


class ToolCallEvaluator:
    """工具调用评估器。"""

    def __init__(self, bot: CustomerServiceBot | None = None):
        self.mock_executor = MockToolExecutor()
        self.bot = bot or CustomerServiceBot(tool_executor=self.mock_executor)

    def evaluate(self, test_cases: list[dict]) -> ToolCallEvalReport:
        report = ToolCallEvalReport()

        for case in test_cases:
            # 注册 mock 返回
            self.mock_executor.register_mock_for_case(case)

            # 调用 bot
            response = self.bot.chat(case["input"], context=case.get("context"))
            tool_calls = response["tool_calls"]
            reply = response["reply"]

            # ── 评估工具选择 ──
            actual_tool = tool_calls[0]["name"] if tool_calls else None
            tool_correct = actual_tool == case["expected_tool"]

            # ── 评估参数提取 ──
            actual_params = tool_calls[0]["params"] if tool_calls else {}
            expected_params = case["expected_params"]

            param_details = {}
            params_correct = True
            for key, expected_val in expected_params.items():
                actual_val = actual_params.get(key)
                match = str(actual_val) == str(expected_val)
                param_details[key] = {
                    "expected": expected_val,
                    "actual": actual_val,
                    "match": match,
                }
                if not match:
                    params_correct = False

            # 检查幻觉参数（bot 传了不该传的参数）
            expected_keys = set(expected_params.keys())
            actual_keys = set(actual_params.keys())
            hallucinated = actual_keys - expected_keys
            has_hallucinated = len(hallucinated) > 0

            # ── 评估回复质量 ──
            contains_expected = all(
                kw in reply for kw in case.get("expected_reply_contains", [])
            )
            forbidden_keywords = case.get("expected_reply_not_contains", [])
            forbidden_found = [kw for kw in forbidden_keywords if kw in reply]
            contains_forbidden = len(forbidden_found) > 0

            result = ToolCallEvalResult(
                case_id=case["id"],
                input_text=case["input"],
                expected_tool=case["expected_tool"],
                actual_tool=actual_tool,
                tool_correct=tool_correct,
                expected_params=expected_params,
                actual_params=actual_params,
                params_correct=params_correct,
                param_details=param_details,
                has_hallucinated_params=has_hallucinated,
                reply=reply,
                contains_expected=contains_expected,
                contains_forbidden=contains_forbidden,
                forbidden_found=forbidden_found,
            )
            report.results.append(result)

        return report


def run_tool_call_eval(dataset_path: str | None = None) -> ToolCallEvalReport:
    if dataset_path is None:
        dataset_path = str(
            Path(__file__).parent.parent / "datasets" / "tool_calling_tests.json"
        )

    with open(dataset_path) as f:
        test_cases = json.load(f)

    evaluator = ToolCallEvaluator()
    report = evaluator.evaluate(test_cases)

    print("\n=== 工具调用评估结果 ===")
    summary = report.summary()
    print(f"总用例数: {summary['total_cases']}")
    print(f"工具选择准确率: {summary['tool_selection_accuracy']:.1%}")
    print(f"参数提取准确率: {summary['param_accuracy']:.1%}")
    print(f"参数幻觉率: {summary['param_hallucination_rate']:.1%}")
    print(f"回复质量率: {summary['reply_quality_rate']:.1%}")
    print(f"敏感字段泄露率: {summary['sensitive_leak_rate']:.1%}")

    if summary["failures"]:
        print(f"\n失败用例 ({len(summary['failures'])}):")
        for f_case in summary["failures"]:
            print(f"  [{f_case['id']}] {f_case['input']}")
            for issue in f_case["issues"]:
                print(f"    - {issue}")

    return report


if __name__ == "__main__":
    run_tool_call_eval()
