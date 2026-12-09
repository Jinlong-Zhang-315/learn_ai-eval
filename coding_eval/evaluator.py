import difflib

from coding_eval.sandbox import run_case

from tracing.telemetry import operation


def create_patch(before, after):
    """
    生成统一Diff格式补丁。

    使用a/和b/路径前缀，
    便于后续Git工具处理及人工审查。
    """

    parts = []

    for name in sorted(before):

        if before[name] == after[name]:
            continue

        diff = difflib.unified_diff(
            before[name].splitlines(keepends=True),
            after[name].splitlines(keepends=True),
            fromfile=f"a/{name}",
            tofile=f"b/{name}"
        )

        parts.extend(diff)

    return "".join(parts)


def run_suite(files, cases):
    """
    使用独立Docker容器运行测试组。

    每条测试重新创建执行环境，
    防止候选代码通过进程状态影响后续测试。
    """

    results = []

    for args, expected in cases:

        result = run_case(
            files,
            args,
            expected
        )

        results.append({
            "input": args,
            "expected": expected,
            **result
        })

    return results


def evaluate_patch(task, files):
    """
    使用隐藏测试验证候选补丁。

    不依赖Agent的最终文本回答，
    只检查真实代码执行结果。
    """

    with operation("eval.verify_patch") as span:

        # 防止候选补丁新增或删除未授权文件。
        if set(files) != set(task["files"]):

            return {
                "passed": False,
                "error": "unexpected_files"
            }

        f2p = run_suite(
            files,
            task["f2p"]
        )

        p2p = run_suite(
            files,
            task["p2p"]
        )

        f2p_passed = all(
            row["passed"] for row in f2p
        )

        p2p_passed = all(
            row["passed"] for row in p2p
        )

        resolved = f2p_passed and p2p_passed

        span.set_attribute(
            "ai_eval.f2p_passed",
            f2p_passed
        )

        span.set_attribute(
            "ai_eval.p2p_passed",
            p2p_passed
        )

        span.set_attribute(
            "ai_eval.passed",
            resolved
        )

        return {
            "passed": resolved,

            "f2p_passed": f2p_passed,

            "p2p_passed": p2p_passed,

            "f2p_results": f2p,

            "p2p_results": p2p,

            "patch": create_patch(
                task["files"],
                files
            )
        }

def validate_task(task):
    """
    对Benchmark本身进行质量检查。

    1. 原始代码上的F2P必须失败。
    2. 原始代码上的P2P必须通过。
    3. 参考补丁必须通过所有测试。
    """

    if not task["f2p"] or not task["p2p"]:

        raise ValueError("测试组不能为空")

    original = evaluate_patch(
        task,
        task["files"]
    )

    gold_files = {
        **task["files"],
        **task["gold"]
    }

    gold = evaluate_patch(
        task,
        gold_files
    )

    checks = {
        "original_f2p_all_failed": all(
            not row["passed"]
            for row in original["f2p_results"]
        ),

        "original_p2p_all_passed":
            original["p2p_passed"],

        "gold_resolved":
            gold["passed"],

        # 参考修复也应满足公开测试。
        "gold_public_passed": all(
            row["passed"]
            for row in run_suite(
                gold_files,
                task["public"]
            )
        )
    }

    if not all(checks.values()):

        raise ValueError(
            f"无效评测任务 {task['id']}: {checks}"
        )

    return checks