from copy import deepcopy

import jsonschema

from coding_eval.sandbox import run_case


def define_tool(name, description, properties):

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False
            }
        }
    }


CODING_TOOLS = [

    define_tool(
        "list_files",
        "列出当前代码仓库中的文件",
        {}
    ),

    define_tool(
        "read_file",
        "读取指定源代码文件",
        {
            "path": {"type": "string"}
        }
    ),

    define_tool(
        "write_file",
        "使用完整的新内容覆盖指定源代码文件",
        {
            "path": {"type": "string"},
            "content": {"type": "string"}
        }
    ),

    define_tool(
        "run_tests",
        "运行公开测试并返回测试反馈",
        {}
    )
]


SCHEMAS = {
    tool["function"]["name"]:
        tool["function"]["parameters"]
    for tool in CODING_TOOLS
}


class CodingEnvironment:

    def __init__(self, files, public_tests):

        # 每个任务拥有独立的文件系统状态。
        self.files = deepcopy(files)

        # 只保存公开测试。
        # 不接收隐藏测试与参考补丁。
        self.public_tests = deepcopy(public_tests)

    def snapshot(self):
        """
        保持与OrderEnvironment相同的接口。

        这样可以复用上一讲的Agent Loop
        和状态快照记录机制。
        """

        return deepcopy(self.files)

    def execute(self, name, arguments):

        if name not in SCHEMAS:

            return {
                "error": "unknown_tool"
            }

        try:

            jsonschema.validate(
                arguments,
                SCHEMAS[name]
            )

        except jsonschema.ValidationError:

            return {
                "error": "invalid_arguments"
            }

        if name == "list_files":

            return {
                "ok": True,
                "files": sorted(self.files)
            }

        if name == "read_file":

            path = arguments["path"]

            if path not in self.files:

                return {
                    "error": "file_not_found"
                }

            return {
                "ok": True,
                "content": self.files[path]
            }

        if name == "write_file":

            path = arguments["path"]

            # 只允许修改任务已有源代码文件。
            # 不允许访问真实宿主机文件系统。
            if path not in self.files:

                return {
                    "error": "forbidden_path"
                }

            content = arguments["content"]

            if len(content) > 20000:

                return {
                    "error": "file_too_large"
                }

            self.files[path] = content

            return {
                "ok": True,
                "path": path
            }

        if name == "run_tests":

            results = []

            for args, expected in self.public_tests:

                result = run_case(
                    self.files,
                    args,
                    expected
                )

                results.append({
                    "input": args,
                    "expected": expected,
                    **result
                })

            return {
                "ok": True,

                # 工具执行成功与测试全部通过
                # 是两个不同的概念。
                "all_passed": all(
                    row["passed"]
                    for row in results
                ),

                "results": results
            }