"""把线上变更与应急处置能力暴露为 MCP server（官方 Python SDK 2.x）。

启动
----
    python mcp_server.py                                  # stdio，本地调试
    python mcp_server.py --transport streamable-http --port 8765

鉴权
----
HTTP 传输：客户端必须带 ``Authorization: Bearer <token>``，服务端从 token
解析 tenant/user，不接受客户端自报归属。

stdio 传输没有 HTTP header，本地调试用环境变量 ``OPS_MCP_TOKEN`` 注入身份；
生产不要用 stdio 对外暴露。

写操作
------
``prepare_change`` 与 ``request_jit_access`` 只创建待审批工单。
审批与执行仍在原服务里，MCP 不能绕过四眼原则。
"""

from __future__ import annotations

import argparse
import os

from mcp.server import MCPServer
from mcp.server.mcpserver import Context

import mcp_tools

server = MCPServer(
    name="change-ops-guard",
    version="1.0.0",
    instructions=(
        "企业线上变更管控与应急处置 MCP 服务。所有工具都以调用者身份执行，租户由 Bearer token 决定。"
        "prepare_change 与 request_jit_access 只创建待审批工单，不会直接执行线上变更；审批结果以工单状态为准。"
    ),
)


def _user(ctx: Context):
    """stdio 用环境变量兜底，HTTP 必须走请求头。"""
    if ctx.headers is None:
        token = os.getenv("OPS_MCP_TOKEN", "")
        return mcp_tools.user_from_headers(
            {"authorization": f"Bearer {token}"} if token else {}
        )
    return mcp_tools.user_from_headers(ctx.headers)


@server.tool(description="查询当前用户所属业务线的服务元数据、影响半径与变更资格（只读）")
def get_service_info(service_id: str, ctx: Context) -> str:
    return mcp_tools.get_service_info(_user(ctx), service_id)


@server.tool(description="检索 Runbook 与变更规范知识库并核查证据；证据不足时明确返回 no_evidence")
def search_runbook(question: str, ctx: Context) -> str:
    return mcp_tools.search_runbook(_user(ctx), question)


@server.tool(description="读取当前用户的变更任务状态、缺失字段与下一步建议")
def get_change_task(ctx: Context, task_id: str | None = None) -> str:
    return mcp_tools.get_change_task(_user(ctx), task_id)


@server.tool(description="查询当前用户最近三条已结束的线上变更与提权记录（只读，带工单来源）")
def recall_ops_history(ctx: Context) -> str:
    return mcp_tools.recall_history(_user(ctx))


@server.tool(description="登记线上变更（rollback/scale_out/traffic_shift）并创建待审批工单；不会直接执行变更")
def prepare_change(
    service_id: str,
    reason: str,
    ctx: Context,
    action_type: str = "rollback",
    task_id: str | None = None,
    expected_revision: int | None = None,
) -> str:
    return mcp_tools.prepare_change(
        _user(ctx), service_id, reason, task_id, expected_revision, action_type=action_type
    )


@server.tool(description="申请目标服务关联数据库的 30 分钟最小权限只读临时提权（JIT Access）待审批单")
def request_jit_access(
    service_id: str,
    reason: str,
    ctx: Context,
    task_id: str | None = None,
    expected_revision: int | None = None,
) -> str:
    return mcp_tools.request_jit_access(
        _user(ctx), service_id, reason, task_id, expected_revision
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="ChangeOps Guard MCP server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    import auth
    import services
    import tickets

    auth.init_auth_db(seed_demo_users=os.getenv("AUTH_SEED_DEMO_USERS", "1") != "0")
    tickets.init_tickets_table()
    services.init_service_db()

    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run(args.transport, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
