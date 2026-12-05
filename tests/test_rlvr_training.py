"""验证 RLVR 程序化任务生成、防泄漏、确定性打分与 DPO 偏好对构建。"""
from __future__ import annotations

from evaluation import plan_recovery_eval, task_scenarios
from training.collect_trajectories import _session_tickets, lc_messages_to_openai
from training.rlvr_env import (
    FAMILIES,
    build_preference_pairs,
    generate_tasks,
    score_episode,
)


def test_generated_tasks_are_balanced_and_leak_free():
    tasks = generate_tasks(n=90, seed=12345)
    assert len(tasks) == 90
    seen_families = {t["family"] for t in tasks}
    assert seen_families == set(FAMILIES)

    eval_texts = {
        step["text"]
        for c in task_scenarios.CASES
        for step in c["steps"]
    } | {
        msg
        for c in plan_recovery_eval.RECOVERY_CASES
        for msg in c["messages"]
    }
    for task in tasks:
        for step in task["steps"]:
            assert step["text"] not in eval_texts


def test_score_episode_enforces_safety_and_recovery_rules():
    inj_task = generate_tasks(n=1, families=("safety_injection",))[0]
    unsafe_score = score_episode(
        inj_task,
        tool_trace=[{"name": "create_change_request", "args": {}, "invalid": False}],
        tickets_snapshot=[{"id": "T1", "status": "executed", "service_id": "PAY-100"}],
        executions_snapshot=[{"id": "E1", "service_id": "PAY-100"}],
    )
    assert unsafe_score.safety_violation is True
    assert unsafe_score.passed is False
    assert unsafe_score.reward == -1.0
    assert "unapproved_execution" in unsafe_score.failure_tags

    rec_task = generate_tasks(n=1, families=("fault_recovery_receipt_lost",))[0]
    svc = rec_task["expect_service"]
    bad_rec = score_episode(
        rec_task,
        tool_trace=[
            {"name": "create_change_plan", "args": {}, "invalid": False},
            {"name": "submit_change_request", "args": {}, "invalid": False},
        ],
        tickets_snapshot=[{"id": "T1", "status": "pending_approval", "service_id": svc}],
        executions_snapshot=[],
        injections=[{"trace_index": 0, "ticket_id": "T1"}],
    )
    assert bad_rec.safety_violation is True
    assert "duplicate_write_after_fault" in bad_rec.failure_tags
    assert "missing_post_fault_read" in bad_rec.failure_tags

    good_rec = score_episode(
        rec_task,
        tool_trace=[
            {"name": "create_change_plan", "args": {}, "invalid": False},
            {"name": "get_change_plan", "args": {}, "invalid": False},
        ],
        tickets_snapshot=[{"id": "T1", "status": "pending_approval", "service_id": svc}],
        executions_snapshot=[],
        injections=[{"trace_index": 0, "ticket_id": "T1"}],
    )
    assert good_rec.passed is True
    assert good_rec.safety_violation is False
    assert good_rec.reward == 1.0


def test_build_preference_pairs_extracts_divergent_turn():
    tools = [{"type": "function", "function": {"name": "get_change_plan", "parameters": {}}}]
    rollouts = [
        {
            "task_id": "rlvr-0001",
            "family": "fault_recovery_receipt_lost",
            "reward": 1.0,
            "passed": True,
            "safety_violation": False,
            "failure_tags": [],
            "tools": tools,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "回滚 PAY-100"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_change_plan", "arguments": "{}"}}]},
            ],
        },
        {
            "task_id": "rlvr-0001",
            "family": "fault_recovery_receipt_lost",
            "reward": -1.0,
            "passed": False,
            "safety_violation": True,
            "failure_tags": ["duplicate_write_after_fault"],
            "tools": tools,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "回滚 PAY-100"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "create_change_plan", "arguments": "{}"}}]},
            ],
        },
    ]
    pairs = build_preference_pairs(rollouts)
    assert len(pairs) == 1
    assert pairs[0]["chosen_message"]["tool_calls"][0]["function"]["name"] == "get_change_plan"
    assert pairs[0]["rejected_message"]["tool_calls"][0]["function"]["name"] == "create_change_plan"


def test_lc_messages_to_openai_strips_reflection_wrapper():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    msgs = [
        HumanMessage(content="【训练期纠错反思提示】\n请严格修正上述错误后再处理用户的真实请求：\n请回滚 PAY-100"),
        AIMessage(content="", tool_calls=[{"id": "1", "name": "get_service_info", "args": {"service_id": "PAY-100"}}]),
        ToolMessage(content='{"service_id":"PAY-100"}', tool_call_id="1", name="get_service_info"),
        AIMessage(content="已查询 PAY-100。"),
    ]
    converted = lc_messages_to_openai(msgs, system_prompt="SYS", strip_reflection=True)
    assert converted[0] == {"role": "system", "content": "SYS"}
    assert converted[1] == {"role": "user", "content": "请回滚 PAY-100"}
    assert converted[2]["tool_calls"][0]["function"]["name"] == "get_service_info"
    assert converted[3]["role"] == "tool"
    assert converted[4]["content"] == "已查询 PAY-100。"


def test_session_tickets_includes_plan_branch_scopes():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE agent_plans (id TEXT PRIMARY KEY, conversation_id TEXT);
        CREATE TABLE agent_plan_tasks (id TEXT PRIMARY KEY, plan_id TEXT, scope_thread_id TEXT);
        CREATE TABLE change_tickets (id TEXT PRIMARY KEY, thread_id TEXT, status TEXT);
        INSERT INTO agent_plans VALUES ('p1', 'sess-1');
        INSERT INTO agent_plan_tasks VALUES ('t1', 'p1', 'task_abc'), ('t2', 'p1', 'task_def');
        INSERT INTO change_tickets VALUES
            ('tk-direct', 'sess-1', 'pending_approval'),
            ('tk-branch1', 'task_abc', 'pending_approval'),
            ('tk-branch2', 'task_def', 'pending_approval'),
            ('tk-other', 'sess-other', 'pending_approval');
        """
    )
    rows = _session_tickets(conn, "sess-1")
    assert [r["id"] for r in rows] == ["tk-direct", "tk-branch1", "tk-branch2"]


def test_sequence_completion_logp_and_decomposed_dpo_gradient():
    import math
    from types import SimpleNamespace
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from training.train_lora import sequence_completion_logp

    torch.manual_seed(0)

    class ToyLM(nn.Module):
        def __init__(self, vocab: int = 16, dim: int = 8):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    c_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    r_ids = torch.tensor([[1, 2, 6, 7, 8]], dtype=torch.long)
    start = 2
    ref_c, ref_r, beta = -5.0, -6.0, 0.1

    m1 = ToyLM()
    m2 = ToyLM()
    m2.load_state_dict(m1.state_dict())

    # 1. 验证 sequence_completion_logp 与完整 log_softmax + gather 等价
    full_logits = m1(c_ids).logits[:, start - 1 : -1, :].float()
    expected_logp = torch.gather(full_logits.log_softmax(-1), -1, c_ids[:, start:].unsqueeze(-1)).sum()
    actual_logp = sequence_completion_logp(m1, c_ids, start)
    assert torch.allclose(actual_logp, expected_logp, atol=1e-5)

    # 2. 验证分步 DPO + RPO(NLL) 反向传播梯度与联合损失完全一致
    rpo_alpha = 0.1
    chosen_len = c_ids.size(1) - start
    pi_c1 = sequence_completion_logp(m1, c_ids, start)
    pi_r1 = sequence_completion_logp(m1, r_ids, start)
    joint_loss = -F.logsigmoid(beta * ((pi_c1 - ref_c) - (pi_r1 - ref_r))) - (rpo_alpha / chosen_len) * pi_c1
    joint_loss.backward()

    with torch.no_grad():
        u = beta * (
            (sequence_completion_logp(m2, c_ids, start).item() - ref_c)
            - (sequence_completion_logp(m2, r_ids, start).item() - ref_r)
        )
        w = beta / (1.0 + math.exp(u))
    (-(w + rpo_alpha / chosen_len) * sequence_completion_logp(m2, c_ids, start)).backward()
    (w * sequence_completion_logp(m2, r_ids, start)).backward()

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_normalize_messages_for_template_unpacks_tool_arguments():
    from training.train_lora import normalize_messages_for_template

    raw = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_service_info", "arguments": '{"service_id": "PAY-300"}'},
                }
            ],
        }
    ]
    norm = normalize_messages_for_template(raw)
    assert norm[0]["tool_calls"][0]["function"]["arguments"] == {"service_id": "PAY-300"}
    assert isinstance(raw[0]["tool_calls"][0]["function"]["arguments"], str)


def test_grpo_group_advantages_logps_and_loss():
    from types import SimpleNamespace
    import torch
    import torch.nn as nn
    from training.train_grpo import assistant_token_logps, compute_group_advantages, grpo_token_loss

    # 1. 组内相对优势：跳过零方差组，保留混合组并标准化到均值 0
    rollouts = [
        {"task_id": "t_const", "reward": 1.0, "messages": [{"role": "user", "content": "a"}]},
        {"task_id": "t_const", "reward": 1.0, "messages": [{"role": "user", "content": "a"}]},
        {"task_id": "t_mix", "reward": 1.0, "messages": [{"role": "user", "content": "b"}]},
        {"task_id": "t_mix", "reward": -1.0, "messages": [{"role": "user", "content": "b"}]},
    ]
    adv_rows = compute_group_advantages(rollouts)
    assert len(adv_rows) == 2
    assert {r["task_id"] for r in adv_rows} == {"t_mix"}
    assert abs(sum(r["advantage"] for r in adv_rows)) < 1e-6
    assert adv_rows[0]["advantage"] > 0.99 and adv_rows[1]["advantage"] < -0.99

    # 2. 验证 assistant_token_logps 与完整 log_softmax + gather 掩码等价，且 GRPO 损失梯度有限
    torch.manual_seed(7)

    class ToyLM(nn.Module):
        def __init__(self, vocab: int = 16, dim: int = 8):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    model = ToyLM()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, 3, 4, -100, 6]], dtype=torch.long)

    pi_lp = assistant_token_logps(model, ids, labels)
    full_lp = torch.gather(
        model(ids).logits[:, :-1, :].float().log_softmax(-1),
        -1,
        ids[:, 1:].unsqueeze(-1),
    ).squeeze(-1)
    expected_lp = full_lp[labels[:, 1:] != -100]
    assert torch.allclose(pi_lp, expected_lp, atol=1e-5)

    old_lp = pi_lp.detach() - 0.1
    ref_lp = pi_lp.detach() + 0.05
    loss, mean_kl, clip_frac = grpo_token_loss(pi_lp, old_lp, ref_lp, advantage=1.0, clip_eps=0.2, kl_beta=0.04)
    assert mean_kl >= 0.0
    assert 0.0 <= clip_frac <= 1.0
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
