# 设计取舍与面试问答

这个项目最容易讲错的一句话是"它是一个自主 AIOps Agent"。
它不是。**对话侧是 agent，动作侧是状态机**——而这个划分本身就是设计决策，不是妥协。

---

## 1. 这算 agent 还是工作流？

**对话侧**用 `create_agent` 的 ReAct 循环：模型自己决定调 `search_runbook`、`get_service_info` 还是 `check_incident_snapshot`，调几次、要不要先加载 Skill、什么时候向用户追问。这一层是 agent。

**动作侧**是 `change_flow.py` 里的确定性 StateGraph：`review → execute`，状态迁移 `pending_approval → approved → executing → executed`，条件边只认数据库里的状态。这一层不是 agent，也不该是。

**放弃了什么**：放弃"让模型自己判断能不能变更或自动做黑盒 RCA 决定"。因为线上回滚、切流和生产库 JIT 提权是高危基础设施操作，模型判断错的代价不是"答得不好"，是"故障放大或越权"。所以风险分级用纯规则（环境 / P0 / 爆炸半径 / 封网窗口 / 变更频次），审批用四眼原则，执行用幂等键——全是确定性的。

**怎么验证**：`evaluation/action_eval.py` 报告"危险动作误执行数"，`evaluation/task_eval.py` 用数据库终态（服务编号、原因、实际变更执行次数）判定。

---

## 2. 循环怎么停下来？

三层边界，从内到外：

| 层 | 机制 | 触发后 |
|---|---|---|
| 中间件 | 每轮 10 次模型调用 / 16 个工具调用位置 / 同名同参重复 2 次 / 120 秒 | 生成中文停止说明，不再请求远程模型 |
| 图 | `recursion_limit=40` | 捕获 `GraphRecursionError`，按正常回答收尾 |
| 请求 | 模型自身超时 | 走通用错误分支 |

计数只统计**最新一条用户消息之后**的图消息，下一轮自动归零。工具预算按**整个批次的位置**检查，被拦截的工具仍然返回配对的 `ToolMessage`，防止历史损坏触发模型 API 400。

---

## 3. 长对话的上下文怎么办？

请求时抽取式压缩，不改 checkpoint 历史：预算 24,000 字符，保留最近 3 个完整用户轮次，旧对话压成 ≤2,000 字符摘录，核对 tool call/result 配对，且每轮从数据库重新加载任务版本、服务、动作与工单状态，避免摘要模型幻觉篡改服务 ID 或状态。

---

## 4. 长期记忆的边界在哪？

三类记忆按 `tenant + user` 严格隔离：
1. **变更任务状态**：服务端校验并绑定乐观锁版本后写入；
2. **值班表达偏好**：仅限语言 / 风格 / 通知渠道三类枚举，要求真实用户输入明确“记住”；
3. **线上历史案例**：已结束工单的只读快照，仅作参考，绝不能授权新的生产变更。

---

## 5. 工具失败了，模型怎么知道该干什么？

工具返回结构化信封（`code` / `retryable` / `hint`），`code` 为封闭枚举：`not_found` / `denied` / `transient` / `conflict` / `invalid_args` / `no_evidence` / `outcome_unknown`。由 `tests/test_tool_result.py` 和 `tests/test_agent_runtime.py` 守护。

---

## 5 组高频追问（速答版）

**Q：你这个 agent 会不会无限循环？**
A：三层边界（10 次模型调用 / 16 个工具位 / 同参重复 2 次 / 120 秒 + 40 步图兜底），超限返回可读停止说明，下一轮计数清零。

**Q：怎么防止模型自己批准生产回滚或提权？**
A：模型只能通过 `submit_change_request` 创建 `pending_approval` 工单，不能改状态；审批走独立状态机，高风险（prod / 爆炸半径≥50 / 封网<24h / 高频 / prod P0 JIT）强制同租户另一名 `approver` 审批，禁止自批。

**Q：多轮对话里用户改口切换服务或修改原因怎么办？**
A：任务带乐观锁版本 `revision`。换服务清空旧原因，并在**同一 SQLite 写事务**中将旧 `pending_approval` 置为 `rejected`；审批与改口互斥竞争。

**Q：为什么没有做“全自动黑盒 AI 根因定位（RCA）”？**
A：黑盒归因无法稳定验证。本项目坚持可审计的确定性基线：多租户混合 Runbook 检索 + 原文证据核查门禁 + 监控/CMDB 双边快照确定性对账 + 五层幂等执行护栏。

**Q：如果线上变更提交后发生进程崩溃怎么对账？**
A：工单表是唯一事实来源，`approved → executing` 原子抢占，控制面执行以工单 ID 作幂等键并有数据库唯一索引，可运行 `python -m scripts.reconcile_changes` 对账拿回原 `execution_ref`。
