# 多任务规划与编排：实现、演示和验证边界

会话支持至多两笔独立服务变更任务并行查询与独立推进。模型通过结构化工具提出任务、服务、原因、动作和依赖；服务端校验后保存并调度。审批与变更执行仍使用原有的归属检查、爆炸半径风险分级、四眼原则和五层幂等链路。

## 一个完整例子

以 `pay-dev / demo1234` 登录，开启新会话，输入：

> 请同时申请两项服务回滚：PAY-300 内存泄漏，PAY-400 核心链路超时。PAY-400 等主管时先处理 PAY-300。

两项服务都归属 `pay-dev`。`PAY-300` 属于 staging/P2 低风险本人确认，`PAY-400` 属于 prod/P0 高爆炸半径，需要同租户的 SRE 主管审批。

1. 模型调用 `get_change_plan`，然后通过 `create_change_plan` 提出计划。
2. 两个服务台账查询并行执行；变更资格校验依赖对应服务查询。
3. 每笔分别创建审批。页面显示两张独立卡片，可逐笔确认、修改、撤回。
4. 确认 `PAY-300` 后它可以立即完成执行；`PAY-400` 仍等待 SRE 主管，期间对话可继续。
5. 输入“只把 PAY-400 的原因改成线程池打满，PAY-300 保持不变”。旧 `PAY-400` 审批作废，仅局部重规划该分支，`PAY-300` 保留原执行流水号。
6. 由 `pay-lead / demo1234` 或 `pay-approver / demo1234` 在审批队列批准 `PAY-400`，模拟控制面生成 `execution_ref` 并回写原会话。

## 模型和调度器各自负责什么

```mermaid
flowchart TD
    U[用户提出多服务请求] --> P[对话模型生成 PlanDraft]
    P --> V[结构校验、工具白名单、依赖校验、归属核验]
    V --> S[持久化计划、任务与步骤]
    S --> A1[PAY-300 查服务]
    S --> B1[PAY-400 查服务]
    A1 --> A2[查策略] --> A3[建待审批单]
    B1 --> B2[查策略] --> B3[建待审批单]
    A3 --> A4[本人确认] --> A5[幂等执行]
    B3 --> B4[等待 SRE 主管审批] --> B5[幂等执行]
    E[用户修改指定任务] --> R[版本检查、撤销旧审批、仅失效受影响步骤]
    R --> S
```

`planning.py` 定义 Pydantic 契约。每个变更分支严格受限于 `lookup_service -> check_policy -> request_change` 三个业务步骤；`await_approval` 与 `execute_change` 由服务端强制追加，模型无法直接调度执行步骤。

## 关键文件与职责

| 文件 | 职责 |
|---|---|
| `planning.py` | `PlanDraft`、任务/步骤契约、无环与前置依赖检查、工具白名单 |
| `plan_store.py` | 计划与分支持久化、事务修改、历史事件、会话映射 |
| `orchestrator.py` | 就绪依赖调度、最多 2 个并行只读步骤、执行租约抢占、有限重试、恢复 |
| `change_tasks.py` | 变更任务版本校验与审批失效事务 |
| `api.py` | Agent 规划工具、计划 HTTP API、逐笔审批匹配、结果回写父会话 |
| `agent_context.py` | 每次模型调用注入服务端计划摘要 |
| `scripts/recover_plans.py` | 独立于模型的计划恢复入口 |
| `evaluation/plan_eval.py` | 业务终态评测、配对恢复对比 |
| `scripts/compare_replanning.py` | 全分支重算与局部重规划对比脚本 |

## 验证

```bash
python -m pytest tests/test_planning.py tests/test_plan_http.py tests/test_plan_recovery_eval.py -q
python -m evaluation.plan_eval --repeat 3 --output work/plan-system.json
python scripts/compare_replanning.py --repeat 10 --output work/replan-comparison.json
```
