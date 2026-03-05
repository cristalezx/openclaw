"""
工具注册表：定义客服机器人可调用的业务系统工具。
eval 时用 mock 数据替代真实调用。
"""

from dataclasses import dataclass, field

# ── 工具 Schema 定义 ─────────────────────────────────────────

TOOL_SCHEMAS = [
    {
        "name": "query_order",
        "description": "查询订单状态。需要 order_id 参数。",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "订单编号",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "query_logistics",
        "description": "查询物流信息。需要 tracking_number 参数。",
        "parameters": {
            "type": "object",
            "properties": {
                "tracking_number": {
                    "type": "string",
                    "description": "物流单号",
                }
            },
            "required": ["tracking_number"],
        },
    },
    {
        "name": "query_balance",
        "description": "查询用户账户余额。需要 user_id 参数。",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {
                    "type": "string",
                    "description": "用户ID",
                }
            },
            "required": ["user_id"],
        },
    },
    {
        "name": "modify_order",
        "description": "修改订单信息（如收货地址）。需要 order_id 和 modifications。",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "订单编号",
                },
                "modifications": {
                    "type": "object",
                    "description": "需要修改的字段",
                },
            },
            "required": ["order_id"],
        },
    },
]


class MockToolExecutor:
    """
    Mock 工具执行器：eval 时注入预设返回值，
    替代真实的业务系统调用。
    """

    def __init__(self):
        self._mock_returns: dict[str, dict] = {}

    def register_mock(self, tool_name: str, params_key: str, return_value: dict):
        """注册 mock 返回值。params_key 用于区分同一工具的不同调用。"""
        key = f"{tool_name}::{params_key}"
        self._mock_returns[key] = return_value

    def register_mock_for_case(self, test_case: dict):
        """从测试用例自动注册 mock。"""
        tool_name = test_case["expected_tool"]
        params = test_case["expected_params"]
        # 用第一个参数值作为 key
        params_key = str(list(params.values())[0])
        self.register_mock(tool_name, params_key, test_case["mock_tool_return"])

    def execute(self, tool_name: str, params: dict) -> dict:
        """执行工具调用（实际返回 mock 数据）。"""
        # 尝试用参数值匹配
        for param_val in params.values():
            key = f"{tool_name}::{param_val}"
            if key in self._mock_returns:
                return self._mock_returns[key]

        # fallback
        return {"error": f"No mock registered for {tool_name} with params {params}"}
