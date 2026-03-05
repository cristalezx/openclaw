"""
意图识别评估器
评估维度：单意图精确匹配、多意图 F1、整体准确率
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from chatbot import IntentClassifier


@dataclass
class IntentEvalResult:
    case_id: str
    input_text: str
    expected: list[str]
    predicted: list[str]
    precision: float
    recall: float
    f1: float
    is_correct: bool  # 完全匹配


@dataclass
class IntentEvalReport:
    results: list[IntentEvalResult] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        """完全匹配准确率。"""
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.is_correct) / len(self.results)

    @property
    def avg_f1(self) -> float:
        """平均 F1 分数（对多意图场景更公平）。"""
        if not self.results:
            return 0.0
        return sum(r.f1 for r in self.results) / len(self.results)

    @property
    def easy_accuracy(self) -> float:
        """简单用例准确率。"""
        easy = [r for r in self.results if r._difficulty == "easy"]
        if not easy:
            return 0.0
        return sum(1 for r in easy if r.is_correct) / len(easy)

    def summary(self) -> dict:
        return {
            "total_cases": len(self.results),
            "accuracy": round(self.accuracy, 4),
            "avg_f1": round(self.avg_f1, 4),
            "failures": [
                {
                    "id": r.case_id,
                    "input": r.input_text,
                    "expected": r.expected,
                    "predicted": r.predicted,
                }
                for r in self.results
                if not r.is_correct
            ],
        }


def compute_f1(expected: list[str], predicted: list[str]) -> tuple[float, float, float]:
    """计算 precision / recall / f1。"""
    expected_set = set(expected)
    predicted_set = set(predicted)

    if not predicted_set:
        return (0.0, 0.0, 0.0)

    tp = len(expected_set & predicted_set)
    precision = tp / len(predicted_set) if predicted_set else 0.0
    recall = tp / len(expected_set) if expected_set else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


class IntentEvaluator:
    """意图识别评估器。"""

    def __init__(self, classifier: IntentClassifier | None = None):
        self.classifier = classifier or IntentClassifier()

    def evaluate(self, test_cases: list[dict]) -> IntentEvalReport:
        """跑完所有意图测试用例并返回报告。"""
        report = IntentEvalReport()

        for case in test_cases:
            predicted = self.classifier.classify(case["input"])
            expected = case["expected_intents"]
            precision, recall, f1 = compute_f1(expected, predicted)
            is_correct = set(expected) == set(predicted)

            result = IntentEvalResult(
                case_id=case["id"],
                input_text=case["input"],
                expected=expected,
                predicted=predicted,
                precision=precision,
                recall=recall,
                f1=f1,
                is_correct=is_correct,
            )
            # 附加难度标记用于分层统计
            result._difficulty = case.get("difficulty", "unknown")
            report.results.append(result)

        return report


def run_intent_eval(dataset_path: str | None = None) -> IntentEvalReport:
    """从文件加载数据集并运行意图评估。"""
    if dataset_path is None:
        dataset_path = str(
            Path(__file__).parent.parent / "datasets" / "intent_tests.json"
        )

    with open(dataset_path) as f:
        test_cases = json.load(f)

    evaluator = IntentEvaluator()
    report = evaluator.evaluate(test_cases)

    print("\n=== 意图识别评估结果 ===")
    summary = report.summary()
    print(f"总用例数: {summary['total_cases']}")
    print(f"完全匹配准确率: {summary['accuracy']:.1%}")
    print(f"平均 F1: {summary['avg_f1']:.1%}")
    if summary["failures"]:
        print(f"\n失败用例 ({len(summary['failures'])}):")
        for f in summary["failures"]:
            print(f"  [{f['id']}] {f['input']}")
            print(f"    期望: {f['expected']}")
            print(f"    实际: {f['predicted']}")

    return report


if __name__ == "__main__":
    run_intent_eval()
