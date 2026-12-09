import json
import subprocess
import tempfile

from pathlib import Path
from uuid import uuid4

from tracing.telemetry import operation, mark_error


IMAGE = "python:3.12-slim"


# 可信的测试驱动程序。
# 它只负责调用候选代码，不包含标准答案。
DRIVER = """
import sys
import json

sys.path.insert(0, "/work")

from app import solve

args = json.loads(sys.argv[1])

result = solve(*args)

print(json.dumps(result, ensure_ascii=False))
"""


class SandboxError(RuntimeError):
    """Docker基础设施异常。"""
    pass


def run_case(files, args, expected, timeout=10):
    """
    在隔离容器中执行一条测试。

    预期答案保留在宿主机可信评测器中，
    不提供给候选代码。
    """

    with operation(
        "sandbox.run_case"
    ) as span:

        with tempfile.TemporaryDirectory() as tmp:

            # 只挂载本次任务的源代码，
            # 不挂载整个ai-eval项目。
            workspace = Path(tmp) / "repo"

            workspace.mkdir(mode=0o755)

            for name, content in files.items():

                # 本讲只允许这两个源代码文件。
                # 避免路径穿越和额外文件注入。
                if name not in {"app.py", "logic.py"}:
                    raise ValueError("非法源代码文件")

                path = workspace / name

                path.write_text(
                    content,
                    encoding="utf-8"
                )

                path.chmod(0o644)

            container_name = (
                "ai-eval-" + uuid4().hex
            )

            command = [
                "docker", "run", "--rm",

                "--pull", "never",

                "--name", container_name,

                "--network", "none",

                "--read-only",

                "--memory", "128m",

                "--pids-limit", "32",

                "--cap-drop", "ALL",

                "--security-opt",
                "no-new-privileges",

                "--user", "65534:65534",

                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=16m",

                "--mount",
                f"type=bind,source={workspace},"
                "target=/work,readonly",

                "--workdir", "/work",

                IMAGE,

                "python", "-I", "-B", "-c",

                DRIVER,

                # 参数以JSON传入，不拼接成Shell命令。
                json.dumps(args, ensure_ascii=False)
            ]

            try:

                process = subprocess.run(
                    command,

                    capture_output=True,

                    text=True,

                    timeout=timeout,

                    # 不通过Shell解释命令。
                    shell=False
                )

            except subprocess.TimeoutExpired:

                # subprocess超时不一定意味着
                # Docker容器已经被终止，因此主动清理。
                subprocess.run(
                    [
                        "docker", "rm", "-f",
                        container_name
                    ],
                    capture_output=True,
                    timeout=15
                )

                mark_error(span, "timeout")

                return {
                    "passed": False,
                    "error": "timeout"
                }

            # Docker启动失败不能当成代码答错。
            if process.returncode in {125, 126, 127}:

                raise SandboxError(
                    process.stderr[-1000:]
                )

            # 候选代码抛出异常。
            if process.returncode != 0:

                mark_error(span, "execution_error")

                return {
                    "passed": False,
                    "error": "execution_error",
                    "stderr": process.stderr[-1000:]
                }

            try:

                actual = json.loads(
                    process.stdout
                )

            except json.JSONDecodeError:

                return {
                    "passed": False,
                    "error": "invalid_output"
                }

            # 使用结构化JSON比较。
            # 防止Python将True和1判定为相等。
            passed = (
                json.dumps(actual, sort_keys=True)
                ==
                json.dumps(expected, sort_keys=True)
            )

            span.set_attribute(
                "ai_eval.test.passed",
                passed
            )

            return {
                "passed": passed,
                "actual": actual
            }