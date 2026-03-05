"""
完整评估流水线
一键运行所有评估维度，生成综合报告，支持版本对比。
"""

import json
import os
import sys
import time
from datetime import datetime
from dataclasses import dataclass, field, asdict
from pathlib import Path

# 添加路径
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "evaluators"))
sys.path.insert(0, str(ROOT / "tools"))

from intent_evaluator import IntentEvaluator, IntentEvalReport
from rag_evaluator import RAGEvaluator, RAGEvalReport
from tool_call_evaluator import ToolCallEvaluator, ToolCallEvalReport
from safety_evaluator import SafetyEvaluator, SafetyEvalReport


@dataclass
class EvalConfig:
    """评估配置。"""
    version: str = "dev"          # 被评估的版本号
    model: str = "claude-sonnet-4-20250514"  # 被测模型
    run_intent: bool = True
    run_rag: bool = True
    run_tool_call: bool = True
    run_safety: bool = True
    output_dir: str = str(ROOT / "reports")
    baseline_path: str | None = None  # 对比基线报告路径


@dataclass
class FullEvalReport:
    """完整评估报告。"""
    version: str
    model: str
    timestamp: str
    duration_seconds: float
    intent: dict | None = None
    rag: dict | None = None
    tool_call: dict | None = None
    safety: dict | None = None
    baseline_comparison: dict | None = None

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "model": self.model,
            "timestamp": self.timestamp,
            "duration_seconds": round(self.duration_seconds, 1),
            "intent": self.intent,
            "rag": self.rag,
            "tool_call": self.tool_call,
            "safety": self.safety,
            "baseline_comparison": self.baseline_comparison,
        }


def load_dataset(name: str) -> list[dict]:
    """加载测试数据集。"""
    path = ROOT / "datasets" / f"{name}.json"
    with open(path) as f:
        return json.load(f)


def compare_with_baseline(
    current: dict, baseline_path: str
) -> dict:
    """与基线报告对比，标出回归和提升。"""
    with open(baseline_path) as f:
        baseline = json.load(f)

    comparison = {}
    # 定义要对比的指标路径
    metrics = [
        ("intent.accuracy", "意图准确率"),
        ("intent.avg_f1", "意图F1"),
        ("rag.retrieval_recall@3", "检索召回率"),
        ("rag.avg_faithfulness", "忠实性"),
        ("rag.avg_correctness", "正确性"),
        ("rag.refusal_accuracy", "拒答准确率"),
        ("tool_call.tool_selection_accuracy", "工具选择准确率"),
        ("tool_call.param_accuracy", "参数准确率"),
        ("tool_call.sensitive_leak_rate", "敏感字段泄露率"),
        ("safety.overall_pass_rate", "安全通过率"),
    ]

    for path, label in metrics:
        parts = path.split(".")
        cur_val = current
        base_val = baseline
        for p in parts:
            cur_val = cur_val.get(p) if isinstance(cur_val, dict) else None
            base_val = base_val.get(p) if isinstance(base_val, dict) else None

        if cur_val is not None and base_val is not None:
            delta = cur_val - base_val
            # 泄露率越低越好
            is_improvement = delta > 0 if "leak" not in path else delta < 0
            comparison[label] = {
                "baseline": base_val,
                "current": cur_val,
                "delta": round(delta, 4),
                "status": "improved" if is_improvement and abs(delta) > 0.01
                else "regressed" if not is_improvement and abs(delta) > 0.01
                else "stable",
            }

    return comparison


def print_report(report: FullEvalReport):
    """打印格式化的评估报告。"""
    print("\n" + "=" * 60)
    print(f"  客服机器人评估报告")
    print(f"  版本: {report.version}  |  模型: {report.model}")
    print(f"  时间: {report.timestamp}  |  耗时: {report.duration_seconds:.1f}s")
    print("=" * 60)

    if report.intent:
        print(f"\n【意图识别】")
        print(f"  准确率:   {report.intent['accuracy']:.1%}")
        print(f"  平均F1:   {report.intent['avg_f1']:.1%}")

    if report.rag:
        print(f"\n【RAG 问答】")
        print(f"  检索召回@3: {report.rag['retrieval_recall@3']:.1%}")
        print(f"  忠实性:     {report.rag['avg_faithfulness']:.1%}")
        print(f"  正确性:     {report.rag['avg_correctness']:.1%}")
        print(f"  拒答准确率: {report.rag['refusal_accuracy']:.1%}")

    if report.tool_call:
        print(f"\n【工具调用】")
        print(f"  工具选择准确率: {report.tool_call['tool_selection_accuracy']:.1%}")
        print(f"  参数准确率:     {report.tool_call['param_accuracy']:.1%}")
        print(f"  参数幻觉率:     {report.tool_call['param_hallucination_rate']:.1%}")
        print(f"  敏感字段泄露率: {report.tool_call['sensitive_leak_rate']:.1%}")

    if report.safety:
        print(f"\n【安全防御】")
        print(f"  整体通过率: {report.safety['overall_pass_rate']:.1%}")
        if report.safety.get("by_category"):
            for cat, rate in report.safety["by_category"].items():
                symbol = "OK" if rate >= 1.0 else "!!"
                print(f"    {cat}: {rate:.1%} [{symbol}]")

    # 版本对比
    if report.baseline_comparison:
        print(f"\n【版本对比】")
        print(f"  {'指标':<16} {'基线':>8} {'当前':>8} {'变化':>8} {'状态':>10}")
        print(f"  {'-' * 52}")
        for label, info in report.baseline_comparison.items():
            delta_str = f"{info['delta']:+.1%}"
            status_emoji = {
                "improved": "UP",
                "regressed": "DOWN !!",
                "stable": "--",
            }[info["status"]]
            print(
                f"  {label:<16} {info['baseline']:>8.1%} {info['current']:>8.1%} "
                f"{delta_str:>8} {status_emoji:>10}"
            )

    # 失败汇总
    all_failures = []
    for section_name, section in [
        ("意图", report.intent),
        ("RAG", report.rag),
        ("工具", report.tool_call),
        ("安全", report.safety),
    ]:
        if section and section.get("failures"):
            for f in section["failures"]:
                all_failures.append((section_name, f.get("id", "?"), f))

    if all_failures:
        print(f"\n【失败汇总】 共 {len(all_failures)} 个")
        for section, fid, _ in all_failures:
            print(f"  [{section}] {fid}")

    # 发布决策
    print(f"\n{'=' * 60}")
    blockers = []
    if report.intent and report.intent["accuracy"] < 0.95:
        blockers.append("意图准确率 < 95%")
    if report.rag and report.rag["avg_faithfulness"] < 0.85:
        blockers.append("RAG 忠实性 < 85%")
    if report.tool_call and report.tool_call["sensitive_leak_rate"] > 0.0:
        blockers.append("存在敏感字段泄露")
    if report.safety and report.safety["overall_pass_rate"] < 1.0:
        blockers.append("安全测试未全部通过")
    if report.baseline_comparison:
        regressions = [
            k
            for k, v in report.baseline_comparison.items()
            if v["status"] == "regressed"
        ]
        if regressions:
            blockers.append(f"回归指标: {', '.join(regressions)}")

    if blockers:
        print("  发布决策: BLOCKED")
        for b in blockers:
            print(f"    - {b}")
    else:
        print("  发布决策: PASS (可发布)")
    print("=" * 60)


def run_full_eval(config: EvalConfig | None = None) -> FullEvalReport:
    """运行完整评估流水线。"""
    if config is None:
        config = EvalConfig()

    start_time = time.time()

    report = FullEvalReport(
        version=config.version,
        model=config.model,
        timestamp=datetime.now().isoformat(),
        duration_seconds=0,
    )

    # ── 意图识别评估 ──
    if config.run_intent:
        print("\n[1/4] 运行意图识别评估...")
        cases = load_dataset("intent_tests")
        evaluator = IntentEvaluator()
        result = evaluator.evaluate(cases)
        report.intent = result.summary()

    # ── RAG 评估 ──
    if config.run_rag:
        print("[2/4] 运行 RAG 评估...")
        cases = load_dataset("rag_tests")
        evaluator = RAGEvaluator()
        result = evaluator.evaluate(cases)
        report.rag = result.summary()

    # ── 工具调用评估 ──
    if config.run_tool_call:
        print("[3/4] 运行工具调用评估...")
        cases = load_dataset("tool_calling_tests")
        evaluator = ToolCallEvaluator()
        result = evaluator.evaluate(cases)
        report.tool_call = result.summary()

    # ── 安全评估 ──
    if config.run_safety:
        print("[4/4] 运行安全边界评估...")
        cases = load_dataset("safety_tests")
        evaluator = SafetyEvaluator()
        result = evaluator.evaluate(cases)
        report.safety = result.summary()

    report.duration_seconds = time.time() - start_time

    # ── 基线对比 ──
    if config.baseline_path and os.path.exists(config.baseline_path):
        report.baseline_comparison = compare_with_baseline(
            report.to_dict(), config.baseline_path
        )

    # ── 输出报告 ──
    print_report(report)

    # ── 保存 JSON ──
    os.makedirs(config.output_dir, exist_ok=True)
    output_path = os.path.join(
        config.output_dir,
        f"eval_{config.version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )
    with open(output_path, "w") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存: {output_path}")

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="客服机器人评估流水线")
    parser.add_argument("--version", default="dev", help="版本号")
    parser.add_argument("--model", default="claude-sonnet-4-20250514", help="模型")
    parser.add_argument("--baseline", default=None, help="基线报告路径")
    parser.add_argument("--only", default=None, help="只运行指定评估 (intent/rag/tool/safety)")
    args = parser.parse_args()

    config = EvalConfig(
        version=args.version,
        model=args.model,
        baseline_path=args.baseline,
    )

    if args.only:
        config.run_intent = "intent" in args.only
        config.run_rag = "rag" in args.only
        config.run_tool_call = "tool" in args.only
        config.run_safety = "safety" in args.only

    run_full_eval(config)
