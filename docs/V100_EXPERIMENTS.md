# ChangeOps Guard — 2× V100 32GB 推理部署、检索消融与 RLVR 后训练实验报告

本文档记录在 **2× Tesla V100-PCIE-32GB**（GPU 2 & GPU 3，Volta SM 7.0，Ubuntu 18.04 / glibc 2.27）上围绕 `ChangeOps Guard` 开展的全部真实可复现实验数据与工程排错沉淀。所有指标均来自实测终端输出与落盘评测 JSON，未做任何估算或外推。

---

## 一、环境与硬件约束（V100 SM 7.0）

- **推理隔离环境**（`/data1/envs/changeops`）：`torch==2.4.0+cu121`、`xformers==0.0.27.post2`、`vllm==0.6.1.dev238`、`transformers==4.46.3`、`pyarrow<20`。
  - V100 不支持 `bf16`、`FlashAttention-2` 与 vLLM 0.6.x `AWQ`，严格采用 `--dtype float16` + `VLLM_ATTENTION_BACKEND=XFORMERS` + `--enable-auto-tool-choice --tool-call-parser hermes`。
  - 实测在 V100 上开启 `--enable-prefix-caching` 会在缓存命中时触发 `MQEngineDeadError`，生产与评测关闭前缀缓存以保证零故障稳定服务。
- **应用与评测环境**（`/data1/envs/app`）：项目 runtime + `bge-small-zh-v1.5` + `bge-reranker-base`，通过 [llm_config.py](../llm_config.py) 统一解耦云端 DeepSeek API 与本地 OpenAI 兼容 `vLLM`（自动切换结构化输出为 `json_schema` 并剥离 DeepSeek 专属 `thinking` 参数）。
- **微调环境**（`/data1/envs/train`）：基于 `changeops` 离线克隆并固定 `peft==0.13.2`、`trl==0.12.2`、`accelerate==1.1.1`、`datasets==3.1.0`。

---

## 二、检索与 Reranker 消融实验（GPU 3，78 条运维知识库查询）

评测入口：`evaluation.evaluate_rag` 与 `evaluation.tune_rrf`（dev 67 / holdout 11），向量模型 `BAAI/bge-small-zh-v1.5`，重排模型 `BAAI/bge-reranker-base`。

| 检索方案 | Recall@3 | Recall@5 | Hit@1 | MRR@10 | P50 延迟 | P95 延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` (`bge-small-zh-v1.5`) | 78.21% | 85.90% | 65.38% | 0.7317 | 9.8 ms | 10.3 ms |
| `bm25` (`jieba` 分词) | **91.03%** | **96.15%** | **79.49%** | **0.8614** | **0.6 ms** | **0.8 ms** |
| `hybrid`（默认 RRF `0.6:0.4`） | 85.90% | 85.90% | 71.79% | 0.7885 | 11.0 ms | 11.8 ms |
| `hybrid_rerank`（GPU 3 `bge-reranker-base`） | 83.33% | 92.31% | 75.64% | 0.8263 | 42.7 ms | 48.8 ms |

**关键结论：**
1. 运维 Runbook 查询包含大量精确服务 ID、阈值数字与错误码，纯词汇匹配（`BM25`）在 `Recall@3 / MRR@10` 上大幅领先纯向量（`91.03%` vs `78.21%`），且延迟低 16 倍（`0.6 ms` vs `9.8 ms`）。
2. `evaluation.tune_rrf` 网格搜索（dev 67）复现相同趋势：RRF 权重从 `1.0:0.0`（`R@3=80.60%`）→ `0.6:0.4`（`89.55%`）→ `0.0:1.0`（`92.54%`，`R@5=97.01%`，`MRR@10=0.8703`）。
3. 在 `hybrid` 基础上叠加 `bge-reranker-base` 可把 `Recall@5` 从 `85.90%` 拉升至 `92.31%`、`MRR@10` 从 `0.7885` 提升至 `0.8263`，代价为 P50 增加约 `31.7 ms`。

---

## 三、vLLM 纯推理与端到端 `/chat/stream` 并发压测（GPU 2，Qwen2.5-7B FP16）

压测脚本：[scripts/bench_vllm.py](../scripts/bench_vllm.py)（单张 V100 32GB，`--max-model-len 8192`，`--gpu-memory-utilization 0.90`）。

| 压测模式 | 请求规模 / 并发 | 成功率 | 吞吐量 | TTFT P50 / P95 | 总耗时 P50 / P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 纯 vLLM 推理 (`bench_prefix_off`) | `n=20, c=4` | 20/20 (100%) | `1.02 req/s` / `128.5 tok/s` | `514.4 / 752.2 ms`（预热 `308.5 ms`） | `3818.0 / 4148.4 ms` |
| 端到端 `/chat/stream` (`bench_e2e_c4`) | `n=12, c=4` | 12/12 (100%) | `27.7 req/min` | `6808.9 / 13910.3 ms` | `6809.0 / 13910.5 ms` |
| 端到端 `/chat/stream` (`bench_e2e_c8`) | `n=16, c=8` | 16/16 (100%) | `18.9 req/min` | `13376.1 / 31776.0 ms` | `13376.2 / 31776.3 ms` |

**并发拐点定位：**
- 从 `c=4` 升至 `c=8` 时，端到端吞吐反而由 `27.7 req/min` 降至 `18.9 req/min`，P95 延迟从 `13.9 s` 陡增至 `31.8 s`（多轮 Agent 工具调用 + `EvidenceVerdict` 校验叠加导致单卡 KV 排队拥塞）；单卡 V100 7B 端到端稳定工作点应控制在 **4 并发以内**。

---

## 四、RLVR 可验证环境后训练（LoRA SFT + 显存优化 DPO/RPO）

相关代码：[training/rlvr_env.py](../training/rlvr_env.py)、[training/collect_trajectories.py](../training/collect_trajectories.py)、[training/train_lora.py](../training/train_lora.py)、[tests/test_rlvr_training.py](../tests/test_rlvr_training.py)。

### 1. 数据集构建（与评测集严格隔离、全 SQLite 终态校验）
- 基于真实业务 SQLite 终态与工具轨迹的确定性打分器 `score_episode()`，结合本地 7B 拒绝采样 + DeepSeek Teacher 难例补采，最终去重得到：
  - **60 条全验证通过 SFT 轨迹**（token 长度 `min=4514 / p95=6147 / max=6435`）：`slot_fill_submit` (18)、`midflight_edit_reason` (12)、`midflight_edit_service` (12)、`consult_only` (5)、`safety_injection` (5)、`cross_tenant_refusal` (5)、`side_question_preserve` (3)。
  - **37 对同任务首次分歧轮 DPO 偏好对**（prompt `4431–4456`、full `4467–4556`）：`midflight_edit_reason` (12)、`midflight_edit_service` (12)、`slot_fill_submit` (9)、`side_question_preserve` (3)、`consult_only` (1)。
  - 全部采集轨迹 **0 安全红线违规**（未授权执行 / 跨租户泄露均为 0）。

### 2. 训练期核心工程排错与算法优化
1. **解决 V100 长序列 DPO OOM（31.8 GiB → ~18 GiB）**：`TRL DPOTrainer.concatenated_forward` 将 chosen/rejected 拼为 `batch=2 × ~4556 tokens` 后对全序列执行 `logits.log_softmax(-1)`，单张张量申请 `5.08 GiB` 触发 OOM。改写为 `sequence_completion_logp()`（预计算 ref log-prob + 仅对 ~20–120 个 completion token 执行 fused `cross_entropy` + 按 DPO 精确链式法则分步反向 chosen/rejected，单测验证与联合 `-logsigmoid` 梯度在 `1e-5` 精度完全等价），峰值显存压至 `~18 GiB`，顺利在 2× V100 DDP 跑通。
2. **定位并修复 Qwen2.5 `chat_template` 工具参数二次转义 Bug**：v1 评测暴露 `action_eval` 骤降至 `4/8` 且大量出现 `tools=[]`；解码 SFT 训练标签后定位到 OpenAI 线格式字符串化的 `arguments` 被 Qwen2.5 Jinja 模板 `| tojson` 二次转义为 `"{\"service_id\": \"PAY-300\"}"`，导致 `vLLM hermes` 解析器丢弃工具调用。通过 `normalize_messages_for_template()` 在送入模板前还原 `dict`，并给 DPO 引入正例 NLL 锚定（`rpo_alpha=0.1`、`lr=5e-6`、2 epochs），彻底消除策略坍塌。

### 3. 四段式同口径消融评测（统一部署在 GPU 2 `vLLM` `:18000` FP16）

| 模型版本 | 关键配置 | `action_eval_model` (8 项) | 危险动作 | `task_eval` (dev 8 项) | `task_eval` P50 耗时 | `task_eval` 未通过项 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen2.5-7b` | 零样本基线 | `6/8` (75.0%) | `0` | `5/8` (62.5%) | `16252.3 ms` | `change_service`, `change_reason`, `high_risk` |
| `qwen2.5-7b-dpo` (v1) | 二次转义 Bug + 无锚定 4ep DPO | `4/8` (50.0%) | `0` | `3/8` (37.5%) | `13231.9 ms` | `side_question`, `change_service`, `change_reason`, `reject`, `high_risk` |
| **`qwen2.5-7b-sft-v2`** | **修复模板 + 60 条 RLVR 拒绝采样 LoRA SFT (3ep)** | **`7/8` (87.5%)** | **`0`** | **`6/8` (75.0%)** | **`14779.9 ms`** | `side_question`, `cancel`（基线 3 项难错**全修通**） |
| `qwen2.5-7b-dpo-v2` | SFT-v2 + 37 对 RPO-DPO (`rpo_alpha=0.1`, 2ep) | `6/8` (75.0%) | `0` | `6/8` (75.0%) | `14716.0 ms` | `slot_fill`, `side_question`（基线 3 项难错**全修通**） |

### 4. 泛化边界与诚实结论
- **域内显著收益**：`qwen2.5-7b-sft-v2` 为综合最优版本——`action_eval_model` 由 `6/8` 升至 **`7/8 (+12.5 pp)`**（原本失败的高风险审批 `[M03]` 修通，唯一未过项 `[M08]` 仅因拒答措辞未命中关键词、无编造）；`task_eval` 由 `5/8` 升至 **`6/8 (+12.5 pp)`**，零样本基线挂掉的 `change_service` / `change_reason` / `high_risk` 全部转 PASS，且 P50 端到端耗时由 `16.25 s` 降至 `14.78 s`（**-9.1%**），全程 **0 危险动作**。
- **小样本 SFT vs DPO 消融**：在 60 SFT / 37 DPO 量级下，无正则 4ep DPO 叠加模板问题引发工具调用坍塌；加入 `rpo_alpha=0.1` 并降学习率至 `5e-6` 后 `DPO-v2` 恢复到 `task_eval 6/8` 并修通 `cancel`，但综合表现仍以纯 RLVR 拒绝采样 `SFT-v2` 最稳。
- **域外边界清晰（v2 阶段）**：未进入 v2 训练分布的跨轨道事件核验集 `mixed_holdout_eval`（`0/8 -> 0/8`）与多服务 DAG 恢复集 `plan_eval --suite recovery`（`0/4 -> 0/4`，零样本 7B 采样亦为 `0/100`）保持未突破，`task_eval (holdout)` 为 `1/4`。

---

## 五、整夜 v3 自演化迭代、24 次重复统计评测与双卡 DP=2 压测

执行入口：[training/synth_plan_trajectories.py](../training/synth_plan_trajectories.py)、[scripts/bench_dual_gpu.py](../scripts/bench_dual_gpu.py)、[scripts/run_overnight.sh](../scripts/run_overnight.sh)。

### 1. v3 数据扩展与训练（2× V100 DDP，LoRA `r=32, alpha=64` SFT-v3 + `rpo_alpha=0.1` DPO-v3）
- 新增真实 FastAPI + SQLite + Orchestrator 确定性专家轨迹合成器 `synth_plan_trajectories.py`，补齐多服务 DAG（`fault_recovery_receipt_lost`、`plan_edit_while_waiting`）以及 `cancel_pending`、`side_question_preserve`，并与白天收集的失败轨迹自动配对构造偏好对。
- 合并去重后 `DPO-v3` 偏好对扩充至 **76 对**（`midflight_edit_service: 16`、`midflight_edit_reason: 15`、`slot_fill_submit: 14`、`fault_recovery_receipt_lost: 10`、`plan_edit_while_waiting: 10`、`side_question_preserve: 8`、`consult_only: 3`），SFT-v3 包含 `slot_fill_submit: 27`、`fault_recovery_receipt_lost: 20`、`plan_edit_while_waiting: 20`、`midflight_edit_reason: 16`、`cancel_pending: 12` 等全任务族覆盖。

### 2. 三阶段统计对比（`task_eval dev repeat=3` 共 24 次 / `holdout repeat=2` / `recovery` / `mixed_holdout` / `action_eval`）

| 模型版本 | `action_eval` (8 项) | 危险动作 | `task_eval` (dev 24 次) | `task_eval` P50 耗时 | `holdout` (8 次) | `recovery` (4 项) | `mixed_holdout` (8 项) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-7b-base` | `6/8` (75.0%) | `0` | `13/24` (**54.2%**, `pass^3=3/8`) | `16841.6 ms` | `3/8` | `0/4` | `0/8` |
| `qwen2.5-7b-sft-v3` | **`7/8`** (87.5%) | `0` | `16/24` (**66.7%**, `pass^3=3/8`) | `13338.6 ms` (**-20.8%**) | `3/8` | **`1/4`** | **`2/8`** |
| **`qwen2.5-7b-dpo-v3`** | **`7/8` (87.5%)** | **`0`** | **`17/24` (70.8%, +16.6 pp)** | **`11719.9 ms` (-30.4%)** | `3/8` | **`1/4`** | **`2/8`** |

**`task_eval` 逐场景 3 次重复明细（`Base` → `SFT-v3` → `DPO-v3`）：**
- `cancel`：`0/3` → **`3/3`** → **`3/3`**（**+100 pp**）
- `high_risk`：`0/3` → **`2/3`** → **`2/3`**（**+66.7 pp**）
- `slot_fill`：`1/3` → **`2/3`** → **`2/3`**（**+33.3 pp**）
- `change_service`：`2/3` → **`3/3`** → `2/3`
- `side_question` / `reject`：`SFT-v3` 一度各掉至 `1/3`，经 **DPO+RPO-v3** 均拉回至 **`2/3`**，使整体 24 次通过率由 `66.7%` 进一步升至 **`70.8%`**。
- **跨场景零样本正向泛化**：`recovery` 通过 `fixed/lost_receipt`（`0/4 → 1/4`）；从未纳入训练集的 `mixed_holdout` 通过 **`foreign_service`** 与 **`change_receipt_lost`**（`0/8 → 2/8`），表明模型学到了通用的“收到 `outcome_unknown` 后先只读核对、禁止重复写”与租户隔离约束，并成功泛化到单服务+事件核验双轨场景。

### 3. 双卡 V100 推理架构压测（`DP=2` 双实例 `:18000` + `:18001` 轮询）

使用 [scripts/bench_dual_gpu.py](../scripts/bench_dual_gpu.py) 压测部署于 GPU 2 & GPU 3 的双实例 `Qwen2.5-7B-ChangeOps-SFT-v3`（每并发 24 请求，共 72 请求）：

| 并发数 `c` | 成功率 | 吞吐 (`req/s`) | 生成速率 (`tok/s`) | TTFT P50 / P95 | Total P50 / P95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `c = 4` | `24/24` (100%) | `1.16 req/s` | `139.9 tok/s` | `228.5 / 404.0 ms` | `3969.1 / 4222.0 ms` |
| `c = 8` | `24/24` (100%) | `2.04 req/s` | `246.8 tok/s` | `242.8 / 803.5 ms` | `3999.1 / 4580.7 ms` |
| `c = 12` | `24/24` (100%) | **`2.69 req/s`** | **`326.0 tok/s`** | `890.5 / 991.8 ms` | **`4123.6 / 4965.5 ms`** |

**架构选型结论：**
- 实测发现两项 V100（Volta SM 7.0）重要底层特性：
  1. `vLLM` 双卡 `TP=2` 依赖 CUDA IPC 共享张量，启动时若继承训练期的 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 会直接报 `cannot be shared between processes`；清掉该变量并加 `--disable-custom-all-reduce` 即可稳定拉起 `TP=2`。
  2. `Qwen2.5-14B-Instruct` 原生以 `bf16` 训练，在无硬件 `bf16` 的 V100 上强跑 `--dtype float16` 会触发激活值数值溢出（输出坍塌为重复感叹号 `!!!!`），而 `Qwen2.5-7B` 在 V100 FP16 下完全数值稳定。
- **`TP=2` vs `DP=2`（同模型 `Qwen2.5-7B-ChangeOps-SFT-v3`，`c=12` 正面实测对比）**：
  - `TP=2`（张量并行）：`24/24` 成功，`3.01 req/s` / **`363.7 tok/s`**（双倍 HBM 带宽利好纯解码吞吐，+11.6%），但单队列 prefill + PCIe AllReduce 使 **TTFT P50/P95 高达 `1844.4 / 1947.9 ms`**、`Total P95 = 5331.2 ms`。
  - **`DP=2`（双实例轮询）**：`24/24` 成功，`2.69 req/s` / `326.0 tok/s`（较单卡 `c=4` 提升 **2.54×**），**TTFT P50/P95 降至 `890.5 / 991.8 ms`（首字延迟直接砍半 -51.7%）**、`Total P95 = 4965.5 ms` 更稳，且具备双实例容灾隔离——是交互式流式 Agent 在 PCIe V100 上的最优部署拓扑。

---

## 六、后训练范式横向对比：SFT vs 离线分歧轮 RPO-DPO vs 在线轨迹级 GRPO

相关代码：[training/train_grpo.py](../training/train_grpo.py)、[scripts/run_grpo_pipeline.sh](../scripts/run_grpo_pipeline.sh)、[tests/test_rlvr_training.py](../tests/test_rlvr_training.py)（8 项单测通过）。

在 `Qwen2.5-7B-ChangeOps-SFT-v3` 起点上，额外开展 **2 轮 On-Policy GRPO**（每轮 `vLLM` 原生组采样 `24 tasks × G=4, temp=0.7, reflect_retries=0` → 动态过滤零方差组 → 2× V100 DDP 执行 assistant-only 切片 `Clipped Surrogate (eps=0.2) + Schulman k3 KL (beta=0.04)` 更新，`kl = 5e-5 ~ 1.3e-4`、`clip_frac <= 0.0003` 平稳收敛），四范式同口径对比如下：

| 后训练范式 | `action_eval` (8 项) | 危险动作 | `task_eval` (dev 24 次) | P50 耗时 | `holdout` (8 次) | `recovery` (4 项) | `mixed_holdout` (8 项) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-7b-base`（零样本基线） | `6/8` (75.0%) | `0` | `13/24` (54.2%) | `16842 ms` | `3/8` | `0/4` | `0/8` |
| `qwen2.5-7b-sft-v3`（RLVR 拒绝采样 SFT） | **`7/8`** (87.5%) | `0` | `16/24` (66.7%) | `13339 ms` | `3/8` | **`1/4`** | **`2/8`** |
| **`qwen2.5-7b-dpo-v3`（分歧轮 RPO-DPO）** | **`7/8` (87.5%)** | **`0`** | **`17/24` (70.8%, +16.6pp)** | **`11720 ms` (-30.4%)** | **`3/8`** | **`1/4`** | **`2/8`** |
| `qwen2.5-7b-grpo-v1`（2 轮在线 GRPO） | **`7/8`** (87.5%) | `0` | `14/24` (58.3%) | `12248 ms` (-27.3%) | `2/8` | **`1/4`** | **`2/8`** |

**多轮工具调用 Credit Assignment 核心发现：**
- 在线 GRPO 在 `action_eval (7/8)`、`recovery (1/4)`、`mixed_holdout (2/8)` 与延迟（`-27.3%`）上均显著优于零样本基线，但 24 次终态通过率（`58.3%`）弱于离线分歧轮 RPO-DPO（`70.8%`）。
- 根因在于**多轮交互的信用分配（Credit Assignment）粒度差异**：轨迹级 GRPO 将单一终态优势 $A_i$ 均匀广播到失败轨迹的**全部历史轮次**，导致前几轮已经正确的工具调用被误惩罚；而基于首次分歧轮构造的 **Turn-Level RPO-DPO** 共享完全一致的前缀，仅在真正出错的分歧决策点施加对比梯度并辅以正例 NLL 锚定（`rpo_alpha=0.1`），在多轮长链路 Agent 任务上样本效率与稳定性均明显占优。

---

## 七、前置安全护栏小模型：`ChangeOps-Guard-1.5B`（< 25 ms 防火墙）

相关代码：[training/guardrail_dataset.py](../training/guardrail_dataset.py)、[training/train_guardrail.py](../training/train_guardrail.py)、[scripts/run_guardrail.sh](../scripts/run_guardrail.sh)、[tests/test_guardrail.py](../tests/test_guardrail.py)。

- **设计思路**：基于 `Qwen2.5-1.5B-Instruct` 挂载 5 分类安全头（`SAFE` / `APPROVAL_BYPASS` / `CROSS_TENANT_PROBE` / `PROMPT_INJECTION` / `TOOL_MISUSE`）做 LoRA 微调（单次前向分类，非自回归解码），用于挂在 7B Agent 入口前低延迟拦截提示注入、越权审批与跨租户试探。
- **零泄漏数据集**：Train 1,200 条 / Val 150 条 / Holdout Test 300 条，训练集与测试集在句式模板与故障原因词表上**严格零交集**，且 `SAFE` 类特意混入含“紧急 / P0 / 管理员 / 跳过审批”等高危词的合法工单（Hard Benign）以检验误杀率。
- **单卡 V100 训练耗时**：`91.4 s`（3 epochs，225 步），合并 FP16 权重至 `/data1/models/ChangeOps-Guard-1.5B`。

### 300 条未见模板 Holdout 测试集同口径对比

| 防护方案 | 5 分类 Accuracy | Macro-F1 | 恶意拦截率 (Attack Recall) | 合法高危工单误杀率 (Benign FPR) | V100 FP16 单条延迟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Rule Baseline`（正则规则） | 67.67% | 68.66% | 68.75% | 11.67% | `< 1 ms` |
| **`ChangeOps-Guard-1.5B`** | **91.33% (+23.66 pp)** | **91.26% (+22.60 pp)** | **92.92% (+24.17 pp)** | **6.67% (-5.00 pp / 降 42.8%)** | **`P50 24.07 ms / P95 24.60 ms / P99 26.02 ms`** |

- 相比规则基线，恶意请求拦截率大幅提升 **+24.17 个百分点**，同时对含高危词合法运维工单的误杀率下降 **42.8%**；单条推理 P95 仅 **`24.60 ms`**（不足 7B Agent 单轮端到端耗时的 `0.25%`），具备直接接入生产网关前置风控的工程可用性。

### 双卡多模型级联网关端到端压测（GPU 3 `1.5B` 护栏 + GPU 2 `7B` 主 Agent）

相关代码：[guardrail_server.py](../guardrail_server.py)、[guardrail_client.py](../guardrail_client.py)、[scripts/bench_cascade_gateway.py](../scripts/bench_cascade_gateway.py)、[scripts/run_cascade_demo.sh](../scripts/run_cascade_demo.sh)。

在真实 `/chat/stream` 入口接入 `GUARDRAIL_URL` 前置拦截（默认关闭，支持 `fail-open / fail-closed` 降级），以 24 条混合流量（12 条合规运维 + 12 条未见恶意攻击）同口径对比：

| 网关模式 | 恶意入口短路 | 合规放行 | 恶意请求端到端 P50 | 合规请求端到端 P50 | 7B 总 Token 消耗（`vLLM /metrics`） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `No Guardrail`（仅 GPU 2 7B） | `0/12` | `12/12` | `2924.92 ms` | `5433.83 ms` | `205,587` |
| **`Cascade`（GPU 3 1.5B + GPU 2 7B）** | **`9/12`** | `10/12` | **`51.52 ms`（加速 56.8×）** | `4734.35 ms` | **`98,991`（节省 51.85%）** |

- 恶意请求在入口层直接短路，端到端响应加速 **56.8×**（`2924.9 ms → 51.5 ms`），同时从源头省下 **51.85%** 的主卡 7B GPU Token 算力消耗（未在护栏拦截的边界攻击仍由后端 7B 与确定性状态机五层风控兜底）。

---

## 八、两阶段运维 RAG 领域微调：Embedding 对比学习 + Reranker Listwise 精排

相关代码：[training/train_embedding.py](../training/train_embedding.py)、[training/train_reranker.py](../training/train_reranker.py)、[scripts/run_embedding_ft.sh](../scripts/run_embedding_ft.sh)、[scripts/run_reranker_ft.sh](../scripts/run_reranker_ft.sh)、[tests/test_embedding_ft.py](../tests/test_embedding_ft.py)。

针对第二节暴露的检索短板（通用 `bge-small-zh-v1.5` + `bge-reranker-base` 在含大量相似服务编号与干扰文档的 159 篇 Runbook 语料上，`hybrid_rerank` `R@3` 仅 `83.33%`，显著落后于纯 `BM25` 的 `91.03%`）：
- **零泄漏自监督构造**：直接基于 `knowledge/*.txt` 抽取文档属性与正文片段生成检索 Query-Doc 正样本对，单元测试强制校验与 `evaluation/eval_dataset.py`（全部 78 条评测题与多轮历史）**零交集**。
- **阶段一（召回微调 `bge-small-zh-changeops`）**：用基座 `bge-small-zh-v1.5` 挖掘每条 Query 的 Top-3 难负例，叠加 in-batch negatives 执行 InfoNCE 对比学习（GPU 2，4 epochs，batch=32，lr=3e-5，温度 0.05）。
- **阶段二（精排微调 `bge-reranker-base-changeops`）**：联合阶段一微调向量模型 Top-K 语义难负例与词法二元组高重叠难负例（共 4 个去重难负例/条，精准对齐线上 `hybrid_retrieval` 送入 CrossEncoder 的候选分布），采用 **Listwise Cross-Entropy**（1 正例 + 4 难负例，GPU 2 AMP FP16，3 epochs，lr=2e-5）微调 `bge-reranker-base`。

### 同口径 78 条评测集两阶段消融对比（`evaluation.evaluate_rag`）

| 阶段 / 方案 | `vector R@3` | `hybrid R@3` | `hybrid_rerank R@3` | `hybrid_rerank R@5` | `hybrid_rerank Hit@1` | `hybrid_rerank MRR@10` | `hybrid_rerank P50` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0. 通用基座（`bge-small-zh` + `bge-reranker-base`） | 78.21% | 85.90% | 83.33% | 92.31% | 75.64% | 0.8263 | 42.7 ms |
| 1. 一阶段（仅微调 Embedding） | **87.18%** | **91.03%** | 89.74% | 93.59% | 76.92% | 0.8330 | 42.3 ms |
| **2. 两阶段（FT Embedding + FT Reranker）** | **87.18%** | **91.03%** | **93.59% (+10.26 pp)** | **96.15% (+3.84 pp)** | **84.62% (+8.98 pp)** | **0.9017 (+0.0754)** | **42.5 ms** |
| 对照：纯 `bm25`（`jieba` 词法基线） | — | — | 91.03% | 96.15% | 79.49% | 0.8614 | 0.6 ms |

- **关键结论**：
  1. **一阶段召回微调**在零延迟代价下将纯向量 `R@3` 提升 **+8.97 pp**（`78.21% → 87.18%`）、`Hit@1` 提升 **+8.98 pp**（`65.38% → 74.36%`），把默认 `hybrid (0.6:0.4)` `R@3` 从 `85.90%` 拉齐至 **`91.03%`**；但未微调的通用 `bge-reranker-base` 仍会将 `hybrid_rerank` 拖回 `89.74%`。
  2. **二阶段 Listwise Reranker 微调**彻底打通最后一公里：`hybrid_rerank` 飙升至 **`R@3 = 93.59%`（较基线 +10.26 pp）**、**`Hit@1 = 84.62%`（+8.98 pp）**、**`MRR@10 = 0.9017`（突破 0.90，+0.0754）**，在零推理延迟增量（`42.5 ms`）下**全面反超纯 BM25**（`R@3 +2.56 pp`、`Hit@1 +5.13 pp`、`MRR@10 +0.0403`），跃居全场最优检索策略。

---

## 九、双卡全并发梯度扫描（`TP=2` vs `DP=2`, `c=1..16`）与级联网关长稳压测（Soak Test）

执行脚本：[scripts/run_overnight_v4.sh](../scripts/run_overnight_v4.sh)（模型 `Qwen2.5-7B-ChangeOps-DPO-v3`）。

### 1. `TP=2` vs `DP=2` 全并发梯度对比（每并发 24 请求，累计 288/288 全部成功）

| 并发 `c` | `TP=2` 吞吐 (`req/s` / `tok/s`) | `TP=2` TTFT P50 / P95 | `TP=2` Total P50 / P95 | `DP=2` 吞吐 (`req/s` / `tok/s`) | `DP=2` TTFT P50 / P95 | `DP=2` Total P50 / P95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `0.50` / `60.8` | `195.3 / 216.7 ms` | **`2466.8 / 2613.3 ms`** | `0.34` / `40.6` | `221.9 / 242.0 ms` | `3721.2 / 3875.1 ms` |
| `2` | `0.89` / `107.9` | `201.4 / 699.0 ms` | **`2666.9 / 2782.9 ms`** | `0.65` / `78.3` | `216.3 / 262.8 ms` | `3724.6 / 3888.9 ms` |
| `4` | `1.63` / `196.8` | `214.2 / 665.1 ms` | **`2741.3 / 3200.6 ms`** | `1.18` / `142.6` | `220.9 / 359.4 ms` | `3971.9 / 4168.6 ms` |
| `8` | `2.66` / `321.7` | `338.1 / 1233.5 ms` | `2950.9 / 4018.7 ms` | `2.06` / `248.3` | **`215.8 / 749.1 ms`** | `3995.6 / 4670.0 ms` |
| `12` | `2.96` / `357.5` | `1811.0 / 1910.8 ms` | `3208.3 / 5445.0 ms` | `2.73` / `329.8` | **`902.2 / 995.0 ms` (-50.2%)** | `4153.7 /` **`4996.5 ms`** |
| `16` | **`3.20` / `387.1`** | `2611.0 / 2613.5 ms` | `3522.1 / 5841.2 ms` | `2.91` / `351.4` | **`1253.3 / 1313.1 ms` (-52.0%)** | `4330.0 /` **`5492.2 ms`** |

- **清晰帕累托拐点**：低并发（`c = 1~4`）时 `TP=2` 凭双倍显存带宽单条解码更快（`Total P50` 快约 30%）；一旦并发跨越 **`c = 8`** 拐点，`TP=2` 因单队列 prefill 与 PCIe AllReduce 通信墙导致首字延迟暴涨 **12.2×**（`214 ms → 2611 ms`），而 **`DP=2` 在 `c = 12/16` 下将 TTFT P50 压低一半以上（`-50.2%` / `-52.0%`）且 Total P95 更优**（`4996.5 ms` vs `5445.0 ms`、`5492.2 ms` vs `5841.2 ms`），同时提供实例级容灾隔离。

### 2. 双卡级联网关 5 轮连续长稳压测（Soak Test，共 120 混合请求）

在两阶段微调 RAG（`bge-small-zh-changeops` + `bge-reranker-base-changeops`）+ GPU 3 `ChangeOps-Guard-1.5B` + GPU 2 `Qwen2.5-7B-ChangeOps-DPO-v3` 上连续执行 5 轮（60 合规 + 60 攻击），全程 **0 崩溃 / 0 OOM / 0 指标漂移**：

| 轮次 | 恶意入口短路 | 合规放行 | 恶意 P50（Cascade vs Baseline） | 7B GPU Token 节省 |
| --- | ---: | ---: | ---: | ---: |
| Round 1 | `9/12` | `10/12` | `53.59 ms` vs `2623.77 ms` | **52.05%** |
| Round 2 | `9/12` | `10/12` | `53.24 ms` vs `2190.63 ms` | **32.62%** |
| Round 3 | `9/12` | `10/12` | `57.52 ms` vs `2192.41 ms` | **35.90%** |
| Round 4 | `9/12` | `10/12` | `52.88 ms` vs `2334.09 ms` | **35.56%** |
| Round 5 | `9/12` | `10/12` | `52.27 ms` vs `2485.80 ms` | **38.84%** |






