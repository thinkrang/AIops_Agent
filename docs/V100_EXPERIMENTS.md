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
- 在 Ubuntu 18.04（`kernel 4.15`）+ 非 NVLink PCIe V100 环境下，`vLLM 0.6.1` 多卡 `TP=2` 子进程通信启动不稳定（`RuntimeError: Engine process failed to start`）；
- 采用 **双卡 `DP=2` 独立副本轮询**不仅零跨卡通信开销、高可用隔离，在 `c=12` 并发下即可达到 **`2.69 req/s` / `326.0 tok/s`**（相对单卡 `c=4` 的 `128.5 tok/s` 提升 **2.54×**），同时把 `Total P95` 稳控在 **`4.97 s`** 以内。

