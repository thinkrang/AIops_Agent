# MCP 工具服务

变更与知识查询能力抽成独立 MCP server：任何支持 MCP 的客户端都能调用，但**拿不到租户之外的数据，也绕不过审批**。

实现见 `mcp_server.py`（协议层）与 `mcp_tools.py`（业务实现，不依赖 SDK）。

## 鉴权边界

MCP 协议本身不携带用户身份，所以：

| 传输 | 身份来源 | 说明 |
|---|---|---|
| `streamable-http` | `Authorization: Bearer <token>` 请求头 | 服务端解析 token 得到 tenant/user |
| `stdio` | 环境变量 `OPS_MCP_TOKEN` | 仅本地调试；stdio 没有 HTTP 头，生产不要对外暴露 |

**客户端不能自报租户。** 如果允许 `{"tenant": "pay"}` 这种参数，
任何能连上 server 的进程都能读别条业务线的服务配置——这正是本项目其他部分一直在守的边界。

token 无效、过期、格式错误统一返回"访问令牌无效或已过期"，不向客户端区分具体原因。

## 工具清单

| 工具 | 类型 | 说明 |
|---|---|---|
| `get_service_info` | 只读 | 服务配置、影响半径、变更资格；跨租户返回 `not_found` |
| `search_runbook` | 只读 | 混合检索 + 证据核查；证据不足返回 `no_evidence` |
| `get_change_task` | 只读 | 当前变更任务、缺失字段、下一步建议 |
| `recall_ops_history` | 只读 | 最近三条已结束线上变更/提权记录，带工单来源 |
| `prepare_change` | **写** | 登记任务并创建 `pending_approval` 工单（rollback / scale_out / traffic_shift / jit_db_read），**不执行线上变更** |
| `request_jit_access` | **写** | 申请 JIT 临时数据库只读提权，同样只创建待审批工单 |

失败一律返回结构化信封（`code` / `retryable` / `hint`），
和主服务的工具契约一致：`not_found`、`no_evidence` 不重试，`transient` 可重试一次。

## 启动与连接

```bash
# HTTP 模式（推荐）
python mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8765

# stdio 模式（本地调试）
OPS_MCP_TOKEN="<token>" python mcp_server.py
```

客户端配置（以 HTTP 为例）：

```json
{
  "mcpServers": {
    "change-ops-guard": {
      "url": "http://127.0.0.1:8765/mcp",
      "headers": { "Authorization": "Bearer <token>" }
    }
  }
}
```

token 通过 `POST /auth/login` 获取，和 Web 端同一套身份系统。

每笔变更拥有独立 `task_id`，重复提交相同申请复用待审批工单。修改已有任务时传回 `task_id` 和 `expected_revision`，旧审批失效仅限该任务。
`get_change_task(task_id=...)` 读取一笔，不带标识时列出最近 20 笔 MCP 任务。

审批交接到 Web 服务的 `POST /tickets/{approval_id}/decision`，body 为 `{"decision":"approve"}` 或 `{"decision":"reject"}`，仍需 Bearer token。
低风险由本人确认，高风险由同租户的其他审批人批准。MCP 不提供批准工具。
Web 与 MCP 必须使用同一个 `AGENT_DATA_DIR` 和签名密钥；MCP 启动会初始化所需表。

## 写操作为什么安全

`prepare_change` 和 `request_jit_access` 只把目标服务、动作、原因和工单绑定参数写入任务表，然后创建 `pending_approval` 工单。它们不调用变更执行接口，也不改工单状态。审批仍走四眼原则，执行仍以工单 ID 为幂等键。

## 已验证

- 单元测试 `tests/test_mcp_tools.py`：无 token 拒绝、token 决定租户、跨租户查服务返回 `not_found`、写操作只创建待审批且执行次数为 0、线程名稳定、双申请互不覆盖、相同申请幂等、修改要求版本。

## 已知限制

- 没有接 OAuth 授权服务器，token 由本项目签发；接入第三方客户端时需要补授权流程。
- stdio 模式靠环境变量注入身份，只适合单人本地调试。
- `search_runbook` 依赖完整检索栈（chromadb + 模型），MCP 服务启动时需要能加载索引。
