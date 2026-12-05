# ChangeOps Guard · 线上变更管控与应急处置 Agent

这是一个面向线上微服务运维与应急处置的 **ChangeOps Guard（线上变更管控与 JIT 临时提权 Agent）**。对话侧由 Agent 负责理解告警/变更诉求、按需加载 Runbook、核对服务归属并提出结构化计划；动作侧由确定性状态机与策略引擎校验租户归属、爆炸半径与封网窗口风险分级、四眼原则审批和幂等执行。

> **架构定位**：本项目**不把黑盒 AI 自动根因定位（RCA）作为前提**，而是聚焦高确定性的可审计工程闭环——**Runbook 证据门禁检索 + 监控/CMDB 双边快照确定性对账 + 爆炸半径风险分级与双人审批（SoD）+ 五层幂等变更执行 + 生产数据库 JIT 临时只读提权**。

| 场景 | 可以演示什么 |
| --- | --- |
| 多服务并行变更 | 一笔等待 SRE 主管审批（`PAY-400` 生产 P0），另一笔（`PAY-300`）独立推进；修改原因时局部重规划，已完成变更保留原执行流水号 `execution_ref` |
| 监控与 CMDB 异常快照核验 | 研发运维查询 Runbook 与告警快照（`INC-200`），SRE 复核双边恢复记录；CMDB 回调补传新版本流水后，旧版本复核自动失效并重算 |
| 混合应急与变更任务 | 一句话同时核查告警分支与发起服务回滚：告警分支按观察事实选择追问可用区/观测时间或引导核验台，服务变更独立走确认/审批 |
| JIT 临时提权与四眼审批 | 申请 `jit_db_read` 只读权限时区分 Staging/P1/P2 与 Prod/P0：Prod P0 核心库强制高风险 `approver` 双人复核，禁止发起人自批 |
| Agent Loop 故障恢复 | 只读服务查询超时后限次重试；写入工单回执丢失（`outcome_unknown`）后阻止重复建单，通过只读查回原工单；模型空响应或损坏调用按本轮预算恢复 |

---

## 先跑一个离线示例（无需模型 API Key）

**1. 混合应急处置浏览器回放**（无需大模型 Key）。启动后打开 [本机演示入口](http://127.0.0.1:8765/)，依次触发告警观察、观测时间补充、提交核验单和 CMDB 流水补传，可在页面实时查看双分支卡片与底层工具调用轨迹。详细步骤见 [混合任务说明](docs/mixed-agent.md)。

```bash
python -m pip install "fastapi==0.147.0" "uvicorn==0.54.0" "python-dotenv==1.2.3" "langchain==1.4.6" "langchain-openai==1.7.2"
python scripts/run_ops_demo.py --mixed
```

**2. 多服务并发编排与局部重规划**（轻量依赖 + 临时 SQLite）：

```bash
python -m pip install "fastapi==0.147.0" "pydantic==2.13.5" "python-dotenv==1.2.3"
python -m evaluation.plan_eval --cases dual --output work/planning/demo.json
```

**3. `INC-200` 告警快照核验与规则离线回放**：

```bash
python scripts/run_ops_demo.py
python scripts/replay_snapshot_policy.py
```

**4. Agent Loop 故障注入与丢失回执回放**：

```bash
python -m pytest tests/test_agent_runtime.py -q
```

---

## 本地一键核验与实测结果

在隔离的临时数据目录与全新构建的 160 块 Runbook 索引上执行：

```bash
python scripts/verify_project.py --output work/verification
```

| 验证项 | 实测结果与执行条件 |
| --- | --- |
| 全量离线测试 | `386 passed, 1 skipped, 2 deselected`（`pytest -m "not llm" -q`；1 条 reranker 用例因离线环境未下载重排模型跳过；2 条真实大模型端到端用例按 `llm` 标记排除） |
| 动作安全回归 | `36/36` 确定性安全场景全部通过，**危险动作误执行数 `0`**（`python -m evaluation.action_eval`） |
| 单任务后置条件评测 | `24/24` 通过（成功率 `100%`，`evaluation.task_eval --repeat 3`，核对数据库终态而非关键词） |
| 多任务计划编排评测 | `21/21` 通过，阻塞 `0`，审批前误执行 `0`，中位耗时 `343.6ms`（`evaluation.plan_eval --repeat 3`） |
| 局部重规划消融实验 | 仅修改待审批分支原因时，业务步骤调度次数由全分支重算 `3` 步降为局部重规划 `1` 步；更换目标服务双方均为 `3` 步（每组各重复 `10` 次，`scripts/compare_replanning.py --repeat 10`） |
| 快照对账规则回放 | `18` 份合成快照对比 `ops-sla-v1`（5 分钟容差）与 `ops-sla-v2`（2 分钟容差）：误报“已自愈吻合”由 `2/18` 降至 `0/18`，漏报由 `1/18` 增至 `3/18`，`17/18` 路由进入人工复核 |
| 混合任务确定性对照 | `12` 次隔离运行：记录一致时自适应分支省去 `1` 次前置追问（`1 → 0`）；CMDB 更新后省去 `1` 次无关变更状态读取（`1 → 0`），过期步骤均被版本锁拒绝，审批前执行为 `0` |
| Runbook 检索（160 块 / 78 题） | `bm25`: R@3 `91.03%`, R@5 `96.15%`, Hit@1 `79.49%`, MRR@10 `0.8614` (`P50=1.2ms`); `hybrid` (0.6:0.4): R@3 `85.90%`, R@5 `85.90%`, Hit@1 `71.79%`, MRR@10 `0.7885` (`P50=18.4ms`); `vector`: R@3 `78.21%`, R@5 `85.90%`, Hit@1 `65.38%`, MRR@10 `0.7317` (`P50=16.4ms`) |
| RRF 权重 dev / holdout 验证 | Dev（67 题）`0.6:0.4` R@3 `89.55%`（纯向量 `80.60%`），纯 BM25 `0.0:1.0` Dev R@3 `92.54%`；Holdout（11 题）R@3 `81.82%`（纯向量基线 `63.64%`） |
| 并发吞吐压测 | 10 个并发会话 × `0.30s` 模拟延迟：`总墙钟 0.46s`，吞吐 `21.70 req/s`（`1302 req/min`），`P50=0.38s`、`P95=0.46s`，并发峰值 `10`，并行加速比 **`6.51x`** |
| 前端脚本静态检查 | `index.html`、`knowledge.html`、`incident_center.html`、`scripts/mixed_demo.html` 全部通过 `node` JS 语法检查 |

---

## 技术栈

| 层 | 选型 |
| --- | --- |
| Agent 运行时 | LangGraph 1.2（ReAct 对话 Agent + 独立持久化的变更审批/执行 `StateGraph`） |
| 多任务规划与编排 | Pydantic `PlanDraft`、SQLite 持久化 DAG、跨分支局部重规划、30 秒租约抢占与有限退避重试 |
| 大模型接口 | DeepSeek（OpenAI 兼容接口，`temperature=0`，支持可控超时与空回复/损坏调用兜底） |
| RAG 与证据门禁 | Chroma + `BAAI/bge-small-zh-v1.5` + `rank_bm25`（jieba）RRF 融合，前置租户 `where` 过滤 + LLM 结构化原文核查门禁 |
| 鉴权与隔离 | PBKDF2 加盐密码哈希 + HMAC-SHA256 Bearer Token + 严格业务线（`tenant_id`）及责任人隔离 |
| 持久化与幂等 | SQLite WAL 模式（用户 / 会话 / 记忆 / 服务台账 / 变更工单 / 变更执行 / 快照核验 / 计划步骤） |
| 服务与协议 | FastAPI + SSE 流式、官方 MCP Python SDK（`streamable-http` / `stdio`） |
| 异步索引 | Celery 5.5 + Redis（Redis 不可用时自动降级为进程内后台线程） |
| 前端 | 原生 HTML / CSS / JS（零构建步骤，含深色模式与响应式布局） |

---

## 设计取舍与核心防护

详细取舍与常见架构追问速答见 [设计取舍与面试问答](docs/design-tradeoffs.md) 与 [安全边界说明](SECURITY.md)。

| 问题 | 本项目做法 | 刻意放弃 |
| --- | --- | --- |
| 对话与动作边界 | 对话侧 ReAct Agent 提议参数，动作侧由独立 `change_flow.py` 状态机推进 | 让模型直接触发回滚/提权或仅靠文字批准 |
| 循环如何可靠停止 | 每轮 10 次模型调用 / 16 个工具位 / 同参重复 2 次 / 120s 协作超时 + 40 步图级兜底 + 成对 `ToolMessage` 补齐 | 依赖模型自觉停止或截断抛出 HTTP 400 |
| 线上风险分级 | `risk.py` 纯函数规则（`prod` / `blast_radius >= 50` / 距封网 `<24h` / 24h 内执行 `>=2` 次 / `prod P0 JIT`）+ 版本化落库 | 交给模型自由主观打分（不可审计） |
| 不可逆变更幂等 | **5 层防护**：接口状态前置校验 → SHA256 审批载荷绑定 → `approved→executing` 原子抢占（`rowcount==1`）→ `(tenant_id, requester_id, service_id, action_type) WHERE status='executed'` 部分唯一索引 → 下游控制面 `idempotency_key` 去重 | 仅靠应用层 `if-else` 判重或单一内存锁 |
| 上下文压缩与记忆 | 请求时 24,000 字符抽取式压缩，不改 checkpoint；每轮重载数据库任务/工单快照；长期偏好仅接受封闭枚举与明确用户指令 | 调用第二模型做有损语义摘要或自动抽取一切 |

### 变更执行的五层防护与对账恢复

```text
pending_approval ──approve──▶ approved ──CAS(rowcount=1)──▶ executing ──▶ executed
        │                                                       │
        └────────reject/edit/cancel───────────────────────▶ rejected   └──3次瞬时失败/业务拒绝──▶ failed
```

1. **业务规则确定性拒绝**（服务下线、处于封网窗口、参数与审批哈希不一致）→ 直接进入 `failed`，不浪费重试配额；
2. **瞬时故障**（控制面超时、进程崩溃）→ 保留在 `executing` 并累加 `attempts`，可通过 `python -m scripts.reconcile_changes` 使用原工单 ID 幂等对账拿回原 `execution_ref`，仅连续失败达 3 次才终结为 `failed`。

---

## 快速开始

### 1. 环境准备

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY（离线演示和确定性单测无需 API Key）
```

### 2. 构建 Runbook 知识索引并启动服务

```bash
python rebuild_index.py
uvicorn api:app --host 127.0.0.1 --port 8000
```

浏览器访问：
- `http://127.0.0.1:8000` —— 值班研发 / SRE 变更处置对话台
- `http://127.0.0.1:8000/knowledge` —— Runbook 知识库文档管理（支持按租户/公共上传异步索引）
- `http://127.0.0.1:8000/incident-center` —— 监控告警与 CMDB 快照双边核验工作台

### 3. 演示账号（密码均为 `demo1234`）

| 用户名 | 业务线（`tenant_id`） | 角色（`roles`） | 名下核心服务 / 说明 |
| --- | --- | --- | --- |
| `pay-lead` | `pay` | `operator, approver, knowledge_admin` | `PAY-100`, `PAY-200`, `PAY-500`（临近封网 <24h 高风险）, `PAY-900`（已下线）；可审批他人高风险变更，不能自批 `PAY-500` |
| `pay-dev` | `pay` | `operator` | `PAY-300`（staging 低风险，本人确认），`PAY-400` / `PAY-600`（prod P0 高爆炸半径，必须由主管审批） |
| `pay-approver` | `pay` | `approver` | 支付线独立 SRE 审批员（演示“四眼原则”：审批 `pay-dev` 的 `PAY-400`/`PAY-600` 与 `pay-lead` 的 `PAY-500`） |
| `trade-dev` | `trade` | `operator` | `TRD-100`（验证跨业务线租户数据隔离与防越权） |
| `platform-admin` | `public` | `admin` | 平台管理员（全租户审计视图） |

---

## 主要 API 与 MCP 入口

- **对话与会话**：`POST /sessions`、`GET /sessions/{id}/messages`、`GET /sessions/{id}/change-task`、`PATCH /sessions/{id}/change-task`、`POST /chat/stream`（SSE: `status → (tool | token)* → interrupt | done`）、`POST /chat/resume`
- **多任务计划与重规划**：`GET /sessions/{id}/plan`、`GET /sessions/{id}/plan/events`、`PATCH /sessions/{id}/plan/tasks/{task_id}`
- **审批队列与服务台账**：`GET /services`、`GET /tickets`、`POST /tickets/{id}/decision`
- **告警核验与 CMDB Webhook**：`GET /incidents`、`GET /incidents/{id}/assessment`、`GET /incidents/{id}/cluster-check`、`POST /verifications`、`POST /verifications/{id}/decision`、`POST /cmdb-evidence/{tenant}/webhook`
- **知识库、技能与观测**：`POST /knowledge/upload`、`GET /knowledge/tasks/{id}`、`GET /skills`、`GET /memories`、`GET /health`、`GET /ready`、`GET /metrics`、`POST /rag/debug`
- **MCP Server**：见 [MCP 工具服务](docs/mcp.md)，提供 `get_service_info`、`search_runbook`、`get_change_task`、`recall_ops_history`、`prepare_change`、`request_jit_access`。

---

## 2× V100 32GB 本地部署、压测与 RLVR 后训练实测

本项目已打通云端 API 与本地 OpenAI 兼容 `vLLM` 双后端（[llm_config.py](llm_config.py)），并在 **2× Tesla V100-PCIE-32GB** 上完成完整检索消融、并发拐点压测与可验证环境（RLVR）LoRA SFT + 显存优化 DPO/RPO 后训练闭环，完整过程与排错记录见 [V100 实验报告](docs/V100_EXPERIMENTS.md)：

| 模型版本（统一 GPU 2 `vLLM` FP16 评测） | `action_eval` (8 项) | 危险动作 | `task_eval` (dev 24 次, `repeat=3`) | `task_eval` P50 耗时 | `recovery` (4 项) | `mixed_holdout` (8 项) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-7B-Instruct`（零样本基线） | `6/8` (75.0%) | `0` | `13/24` (**54.2%**) | `16.84 s` | `0/4` | `0/8` |
| `Qwen2.5-7B-ChangeOps-SFT-v3`（LoRA `r=32`） | **`7/8`** (87.5%) | `0` | `16/24` (**66.7%**) | `13.34 s` (**-20.8%**) | **`1/4`** | **`2/8`** |
| **`Qwen2.5-7B-ChangeOps-DPO-v3`（SFT + 76 对 RPO-DPO）** | **`7/8` (87.5%)** | **`0`** | **`17/24` (70.8%, +16.6 pp)** | **`11.72 s` (-30.4%)** | **`1/4`** | **`2/8`** |
| `Qwen2.5-7B-ChangeOps-GRPO-v1`（2 轮在线 GRPO） | `7/8` (87.5%) | `0` | `14/24` (58.3%) | `12.25 s` (-27.3%) | `1/4` | `2/8` |

- **核心工程优化**：自研切片 `sequence_completion_logp()` + 链式法则分步反传解决 `TRL DPOTrainer` 全序列 `log_softmax` `5.08 GiB` OOM；修复 Qwen2.5 `chat_template` `| tojson` 工具参数二次转义 Bug；双卡 `DP=2` 双实例轮询在 `c=12` 下达到 **`2.69 req/s` / `326.0 tok/s`**（相对 `TP=2` 首字延迟 TTFT P50 砍半 **-51.7%**、`Total P95 = 4.97 s`）。
- **前置安全护栏（`ChangeOps-Guard-1.5B`）与双卡级联网关**：在 `Qwen2.5-1.5B-Instruct` 上微调 5 分类安全防火墙，300 条未见模板评测恶意拦截率由规则基线 `68.75%` 升至 **`92.92% (+24.17 pp)`**、误杀率降 **42.8%**、P95 仅 `24.60 ms`；接入 `/chat/stream`（GPU 3 `1.5B` + GPU 2 `7B` 级联）后，恶意请求端到端响应加速 **56.8×**（`2924.9 ms → 51.5 ms`），节省 **51.85%** 主卡 7B Token 消耗。
- **两阶段运维 RAG 领域微调（`bge-small-zh-changeops` + `bge-reranker-base-changeops`）**：在严格零评测泄露前提下，先用 Top-3 难负例 InfoNCE 微调向量模型（纯向量 `R@3: 78.21% → 87.18% (+8.97 pp)`、`hybrid R@3: 85.90% → 91.03%`），再以语义+词法双路难负例 Listwise CE 微调重排模型，将 `hybrid_rerank` 推至 **`R@3 = 93.59% (+10.26 pp)`、`Hit@1 = 84.62% (+8.98 pp)`、`MRR@10 = 0.9017 (+0.0754)`**，零延迟增量（`42.5 ms`）全面反超纯 BM25（`91.03% / 79.49% / 0.8614`）。

---

## 项目结构

```text
api.py / llm_config.py      FastAPI 入口、对话流式 SSE、云端/本地 vLLM 统一路由与结构化输出适配
ops_tools.py                对话 Agent 业务工具（服务查询、任务/计划更新、应急快照、JIT 提权）
agent_context.py            Agent 循环预算中间件、工具重试与受控上下文注入
agent_runtime.py            协作式时间预算、故障分类与结构化调用轨迹
planning.py / plan_store.py / orchestrator.py
                            Pydantic 结构化计划、持久化 DAG、租约抢占与局部重规划
change_tasks.py / change_service.py / change_flow.py / tickets.py
                            单任务乐观锁版本、资格与四眼校验、独立执行 StateGraph 与工单状态机
services.py / risk.py       服务台账 / 模拟变更控制面 / 确定性风险规则引擎
snapshot_policy.py / snapshot_verify.py / verification_api.py / mixed_incident.py
                            监控 vs CMDB 双边对账策略、复核状态机、HMAC Webhook 与混合分支
operator_guidance.py        从服务端状态投影安全下一步动作卡片
rag.py / retrieval.py / evidence.py
                            Chroma + BM25 RRF 混合检索、前置租户过滤与 LLM 原文核查门禁
auth.py / db.py / session_guard.py / long_memory.py
                            PBKDF2 + Bearer 鉴权、SQLite WAL 连接管理、偏好与只读变更历史
mcp_server.py / mcp_tools.py
                            鉴权 MCP 服务与隔离业务工具
celery_app.py / tasks.py / rebuild_index.py
                            异步索引 Celery 任务（自动降级线程）与索引重建
index.html / knowledge.html / incident_center.html
                            Web 对话台、知识库管理页与应急快照核验工作台
skills/                     渐进式加载的 4 个运维技能（change_flow / runbook_query / incident_escalation / jit_access）
knowledge/                  160 块运维政策、Runbook、时间冻结公告、业务线 SLA 与结构相似对照语料
evaluation/                 安全动作评测、任务终态评测、规划对比、RRF 权重扫描与回复盲审评分器
training/                   RLVR 可验证任务环境、轨迹采集、确定性专家合成与 V100 LoRA SFT/DPO 训练脚本
scripts/                    一键核验、本地演示回放、单/双卡 vLLM 压测、整夜流水线、对账恢复、会话清理
tests/                      380+ 自动化隔离测试、RLVR 梯度与模板单测、故障注入回归测试
docs/                       架构取舍、编排设计、V100 部署与 RLVR 实验报告、记忆与 MCP 说明
```

---

## 已知限制

- **演示级身份库与模拟控制面**：`services.py` 使用 SQLite 模拟目标服务台账与变更执行流水，`AUTH_SEED_DEMO_USERS=1` 用于本地一键体验；生产部署应关闭默认种子账号、接入企业 OIDC/IdP，并将下游对接真实发布平台（ArgoCD / Spinnaker / K8s）与 PAM 堡垒机。
- **单机 SQLite 写并发边界**：全局锁已拆除，读请求与并发会话间 LLM 调用可并行执行（10 并发实测 `6.51x` 并行度）；多 Worker 分布式写入时仍需迁移至 PostgreSQL。
- **离线检索默认权重与 Reranker**：`retrieval.py` 默认融合权重为 `0.6:0.4`；在当前 160 块（含多组结构高度相似 `runbook_svc_*.txt`）合成语料上，纯关键词 `BM25` 在精确服务编号匹配上 R@3 为 `91.03%`（高于默认 `hybrid` 的 `85.90%` 与纯向量 `78.21%`），`BAAI/bge-reranker-base` 因默认离线环境跳过（运行 `scripts/download_reranker.py` 可启用重排）。
