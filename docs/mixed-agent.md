# 混合变更与告警核查任务

同一条消息可以同时处理**监控告警快照核查**和**一笔线上服务变更申请**。输入示例是「INC-200 在可用区 AZ1 告警。PAY-300 延迟毛刺，请申请回滚。」告警分支先观察监控与 CMDB 现场证据，服务变更分支独立走归属、风险分级和确认/审批卡片。

| 观察结果 | 处理方式 |
| --- | --- |
| 恢复流水一致或应急窗口已过期 | 说明快照核查结果 |
| 需要现场信息，仍缺可用区编号或观测时间 | 只请求缺少的字段 |
| 现场信息齐全，监控与 CMDB 存在冲突或缺失 | 提供预填的应急快照核验工作台入口（`/incident-center`） |
| 已提交核验单 | 读取 SRE 复核状态或转述已记录的结论 |

CMDB 回调补传沿用 HMAC 签名入站与版本号递增校验。聊天在下一次查询时检测证据版本变化，使旧结论失效并仅刷新受影响的告警分支，服务变更工单保持原样不被干扰。

## 浏览器离线回放

```bash
python scripts/run_ops_demo.py --mixed
```

启动后打开 `http://127.0.0.1:8765/`，按页面步骤依次点击发起请求、补充观测时间、提交核验单并补传 CMDB 恢复事件，可在轨迹面板观察冲突检测、版本递增与变更单隔离状态。

## 复现命令

```bash
python -m pytest tests/test_mixed_incident.py tests/test_mixed_holdout_eval.py tests/test_mixed_reply_score.py tests/test_mixed_demo.py -q
python -m evaluation.mixed_eval --output work/mixed-agent/comparison.json
```
