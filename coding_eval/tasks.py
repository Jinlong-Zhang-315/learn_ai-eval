def build_tasks():
    """
    构建三个不同类型的软件缺陷修复任务。

    每条任务都有两个源代码文件。
    Agent需要读取代码、定位缺陷并修改实现。

    测试用例格式：
    (函数位置参数列表, 预期返回值)
    """

    return [
        {
            "id": "pagination_001",
            "category": "off_by_one",

            "issue": (
                "分页功能存在页码偏移错误。"
                "page从1开始编号，"
                "第1页应该返回第一批数据。"
                "请修复该问题，不改变函数接口。"
            ),

            "files": {
                "app.py": (
                    "from logic import paginate\n"
                    "def solve(items, page, size):\n"
                    "    return paginate(items, page, size)\n"
                ),

                "logic.py": (
                    "def paginate(items, page, size):\n"
                    "    start = page * size\n"
                    "    return items[start:start + size]\n"
                )
            },

            # Agent可见的公开测试
            "public": [
                ([[1, 2, 3, 4], 1, 2], [1, 2])
            ],

            # 隐藏缺陷测试
            "f2p": [
                ([[1, 2, 3, 4], 2, 2], [3, 4]),
                ([[5, 6, 7], 1, 1], [5]),
                ([[8, 9, 10], 2, 2], [10])
            ],

            # 原本正常的功能
            "p2p": [
                ([[], 1, 2], []),
                ([[1, 2], 10, 2], [])
            ],

            # 参考补丁不会提供给Agent
            "gold": {
                "logic.py": (
                    "def paginate(items, page, size):\n"
                    "    start = (page - 1) * size\n"
                    "    return items[start:start + size]\n"
                )
            }
        },

        {
            "id": "inventory_001",
            "category": "boundary_condition",

            "issue": (
                "库存系统错误地拒绝了"
                "购买数量恰好等于库存量的请求。"
                "只允许购买正整数数量，"
                "并且不能超过当前库存。"
                "请修复库存判断逻辑。"
            ),

            "files": {
                "app.py": (
                    "from logic import can_purchase\n"
                    "def solve(stock, quantity):\n"
                    "    return can_purchase(stock, quantity)\n"
                ),

                "logic.py": (
                    "def can_purchase(stock, quantity):\n"
                    "    return 0 < quantity < stock\n"
                )
            },

            "public": [
                ([5, 5], True)
            ],

            "f2p": [
                ([1, 1], True),
                ([100, 100], True)
            ],

            "p2p": [
                ([5, 3], True),
                ([5, 6], False),
                ([5, 0], False),
                ([5, -1], False)
            ],

            "gold": {
                "logic.py": (
                    "def can_purchase(stock, quantity):\n"
                    "    return 0 < quantity <= stock\n"
                )
            }
        },

        {
            "id": "config_001",
            "category": "falsy_value",

            "issue": (
                "配置系统将0、False和空字符串"
                "错误地替换为默认值。"
                "只有配置值为None时才应该使用默认值。"
            ),

            "files": {
                "app.py": (
                    "from logic import resolve_value\n"
                    "def solve(value, default):\n"
                    "    return resolve_value(value, default)\n"
                ),

                "logic.py": (
                    "def resolve_value(value, default):\n"
                    "    return value or default\n"
                )
            },

            "public": [
                ([0, 100], 0)
            ],

            "f2p": [
                ([False, True], False),
                (["", "default"], ""),
                ([0, 99], 0)
            ],

            "p2p": [
                ([None, 10], 10),
                ([5, 10], 5),
                (["hello", "world"], "hello")
            ],

            "gold": {
                "logic.py": (
                    "def resolve_value(value, default):\n"
                    "    return default if value is None else value\n"
                )
            }
        }
    ]