"""生成 AIOps 运维与 Runbook 语料（含版本冲突、时效窗口、结构相似服务卡与邻近干扰文档），写入 knowledge/ 目录。"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = BASE_DIR / "knowledge"

DOCS = {
    # ---------- 6 组 2025 vs 2026 版本冲突文档（答案必须取 2026 新版） ----------
    "rollback_sla_2025.txt": """2025版核心服务回滚SLA规范

P0核心服务故障发现后需在15分钟内完成回滚审批。
回滚完成后需持续观察10分钟再关闭告警。
本规范适用于2025年度所有生产核心集群（已被2026版替代）。
""",
    "rollback_sla_2026.txt": """2026版核心服务回滚SLA规范

P0核心服务故障发现后需在5分钟内完成回滚审批并触发止血。
回滚完成后需持续观察30分钟且P99延迟回落至基线后方可解除告警。
本规范自2026年1月1日起全面生效，替代2025版SLA规范。
""",
    "freeze_policy_2025.txt": """2025版大促封网窗口规定

封网前12小时内禁止常规发布，紧急变更需架构师审批。
每次封网最多允许申请1次白名单例外。
本规定适用于2025年度大促保障（已过期）。
""",
    "freeze_policy_2026.txt": """2026版大促封网窗口规定

距封网窗口开始不足24小时起，所有变更升级为高风险，必须由另一位SRE审批（四眼原则）。
封网期间允许紧急止血回滚，但同一个服务24小时内最多允许两次白名单例外变更。
本规定自2026年1月1日起生效。
""",
    "jit_ttl_2025.txt": """2025版数据库临时提权期限规范

生产数据库只读提权单次有效时长为60分钟，可续期一次。
临时账号权限由DBA手动回收。
本规范已被2026版替代。
""",
    "jit_ttl_2026.txt": """2026版数据库临时提权期限规范

生产与预发数据库只读提权（jit_db_read）单次默认时长为30分钟，到期由IAM网关自动回收，不可自动续期。
每次提权仅限脱敏只读查询，prod P0核心库必须经过四眼审批。
""",
    "canary_policy_2025.txt": """2025版灰度切流比例规范

常规发布首批次切流比例为25%，观察5分钟后可直接全量。
本规范已被2026版取代。
""",
    "canary_policy_2026.txt": """2026版灰度切流比例规范

常规发布首批次切流比例为10%，观察15分钟且5xx错误率低于0.05%后方可逐批放量。
切流比例支持与熔断器自动降级策略联动。
""",
    "alert_dedup_2025.txt": """2025版监控告警收敛与快照比对规范

监控快照与CMDB流水时间偏差容差为5分钟（ops-sla-v1）。
本规范已被2026版收紧替代。
""",
    "alert_dedup_2026.txt": """2026版监控告警收敛与快照比对规范

监控快照与CMDB恢复流水的时间偏差容差收紧为2分钟（ops-sla-v2），超出2分钟一律进入人工SRE复核队列。
版本不一致时自动触发stale状态重算，禁止依据旧结论直接操作。
""",
    "oncall_escalation_2025.txt": """2025版值班升级响应时限

P1告警超过30分钟未响应升级至部门主管。
本规范已被2026版替代。
""",
    "oncall_escalation_2026.txt": """2026版值班升级响应时限

P0告警超过3分钟、P1告警超过10分钟未认领自动升级至值班SRE主管。
升级工单必须附带当前监控快照链接与已执行的只读核查结果。
""",

    # ---------- 4 篇时效性公告 ----------
    "freeze_1111_2026.txt": """2026双11全链路封网保障公告

2026年11月10日00:00至11月12日00:00为一级封网冻结期。
封网期间常规功能发布全面冻结，仅保留紧急止血回滚与副本扩容通道。
双11封网期间紧急扩容最高审批时限为3分钟。
""",
    "freeze_1212_2026.txt": """2026双12大促封网通知

2026年12月11日18:00至12月12日23:59进入二级封网期。
非P0服务禁止变更，P0服务回滚需双SRE审批。
""",
    "spring_festival_oncall_2027.txt": """2027春节值班与变更管控通知

1月20日00:00起暂停所有非紧急基础设施升级与数据库结构变更，2月5日恢复常规窗口。
春节封网期间仅受理P0故障止血与只读JIT排障提权。
""",
    "quota_adjust_notice.txt": """临时资源配额与副本上限调整通知

自本次调整通知发布起，PAY-300测试环境扩容单次默认调整目标副本上限为16个（原为8个），单副本QPS基线仍为100。
生产环境PAY-400单次扩容需SRE审批员复核。
""",

    # ---------- 8 篇高频运维专题与流程文档 ----------
    "k8s_rollback_sop.txt": """Kubernetes服务标准回滚SOP

1. 回滚操作仅回退至prev_version，不支持跨三个以上大版本直接回退。
2. 回滚前必须核对镜像摘要与ConfigMap版本是否兼容。
3. 回滚命令由ChangeOps执行网关幂等下发，携带ticket_id作为唯一幂等键。
""",
    "scale_out_sop.txt": """弹性扩容（scale_out）操作规范

1. 扩容平均耗时约2至5分钟（含镜像拉取与Readiness探针就绪）。
2. 当CPU利用率持续超过75%或连接池等待队列积压时建议扩容。
3. 单次扩容不得超过当前副本数的2倍，防止下游数据库被突发连接打垮。
""",
    "traffic_shift_sop.txt": """同城双活切流（traffic_shift）规范

1. 单可用区出现网络丢包或AZ级故障时可执行流量切换。
2. 切流前需确认对端可用区剩余容量至少保留40%安全冗余。
3. 切流后需观察目标可用区延迟与错误率5分钟。
""",
    "idempotency_spec.txt": """变更网关幂等与断联对账规范

1. 所有变更写操作采用5层防重保护，底层以change_tickets局部唯一索引兜底。
2. 若发布网关调用超时返回outcome_unknown，禁止直接重提新工单，应先查原工单或运行reconcile_changes对账。
3. 瞬时故障最多自动重试3次，超过上限转入failed终态。
""",
    "cmdb_webhook_spec.txt": """CMDB部署事件回调与乐观锁规范

1. CMDB部署流水通过HMAC-SHA256签名推送至webhook端点。
2. 事件严格按source_version单调递增应用，低版本乱序事件会被标记为ignored_old_version并忽略。
3. 收到高版本新证据后，系统自动将已解决的核验单回退为pending_recheck。
""",
    "audit_retention_policy.txt": """变更审计日志与轨迹保留规范

1. 所有change_tickets与change_task_events至少保留180天，供事后安全与故障复盘审计。
2. 已被拒绝或撤回的申请允许保留历史记录，但不会阻止同一服务后续发起新的变更。
""",
    "cluster_az_spec.txt": """可用区（AZ）与维护窗口说明

1. 华东可用区A（AZ1）常规维护窗口为10:00-20:00，免额外维护单。
2. 华北可用区B（AZ2）属于高敏金融专区，任何变更需先确认对应maintenance_windows维护单，允许时段为11:00-21:00。
""",
    "postmortem_timeline.txt": """故障复盘（Postmortem）提交时限

1. P0故障恢复后24小时内必须提交初版时间线，72小时内完成正式复盘评审。
2. P1故障需在恢复后3个工作日内补全根因与改进行动项（Action Item）。
""",

    # ---------- 10 篇领域细分 Runbook（对应原 category_* 10题） ----------
    "runbook_redis_cluster.txt": """Redis缓存集群应急Runbook

1. 主从同步延迟超过10秒或命中率骤降至70%以下时，禁止直接重启主节点。
2. 应对大Key或热Key打满CPU时，优先开启本地一级缓存降级或限流保护。
""",
    "runbook_mysql_primary.txt": """MySQL主库高负载应急Runbook

1. 主库活跃连接数超过85%时，优先排查慢查询并执行只读limit限流，严禁直接kill业务核心连接池以外的复制线程。
2. 需要线上查表定位锁等待时，通过jit_db_read申请30分钟只读提权。
""",
    "runbook_kafka_lag.txt": """Kafka消费积压处置Runbook

1. 消费Lag持续增长超过50万条时，可通过scale_out增加消费者Pod数量（不超过分区Partition总数）。
2. 若存在毒丸消息阻塞分区，需在工单中注明skip_offset原因后交由SRE处置。
""",
    "runbook_gateway_5xx.txt": """API网关5xx突增处置Runbook

1. 上游返回502/504比例超过1%持续2分钟时，先比对monitoring快照与CMDB最近1小时发布记录。
2. 若确认由新版本引入，立即提交rollback回滚至prev_version。
""",
    "runbook_oom_killed.txt": """容器OOMKilled频繁重启Runbook

1. Pod在10分钟内因OOMKilled重启超过3次时，优先执行版本回滚或临时调高Memory Limit。
2. 排查堆转储（Heap Dump）前需申请临时只读诊断权限。
""",
    "runbook_dns_resolution.txt": """CoreDNS解析超时Runbook

1. 节点DNS解析耗时P99超过50ms时，检查conntrack表使用率与NodeLocal DNSCache状态。
2. 不建议在未确认宿主机网络健康前直接驱逐CoreDNS全部副本。
""",
    "runbook_tls_cert.txt": """TLS证书过期与续签Runbook

1. 网关证书剩余有效期少于7天触发P1告警，需在24小时内完成证书热更新。
2. 证书变更必须先在staging验证链完整性后方可推全。
""",
    "runbook_mq_dlq.txt": """死信队列（DLQ）告警处置Runbook

1. 支付与清结算死信队列消息数大于0时，禁止直接清空队列，必须先核对幂等键后重放。
2. 批量重放需提交高危变更单并由approver复核。
""",
    "runbook_jvm_gc.txt": """JVM FullGC停顿过长Runbook

1. 业务容器FullGC单次停顿超过1.5秒且触发健康检查摘除时，先摘除单节点流量保留现场。
2. 连续多实例出现FullGC风暴时优先回滚最近一次依赖包升级。
""",
    "runbook_ingress_waf.txt": """WAF与限流规则误杀Runbook

1. 误杀率超过0.5%时，立即将WAF策略切换为观察模式（dry_run）并保留原始拦截日志。
2. 严禁直接关闭全站WAF防护开关，只能针对特定规则ID做灰度放行。
""",

    # ---------- 干扰文档（语义相近但不泄露负例答案，凑足 ~152 chunks） ----------
    "ops_shift_handover.txt": """SRE值班交接班规范
每日早9:30与晚21:30进行值班交接，需同步遗留告警、待观察变更单与封网倒计时状态。交接双方需在值班平台确认交接记录。""",
    "ops_alert_channel.txt": """告警通知渠道与静默规则
P0告警同步推送电话、短信与值班群；P2告警仅推送值班群通知。计划内变更静默窗口需绑定已批准的变更工单号。""",
    "ops_dashboard_guide.txt": """可观测性大盘使用指南
核心监控大盘按业务线划分为支付大盘、交易大盘与基础组件大盘。指标默认聚合粒度为1分钟，原始明细保留14天。""",
    "ops_log_masking.txt": """日志脱敏与合规采集规范
所有进入集中式日志平台的业务字段必须对身份证号、银行卡号、手机号做掩码脱敏，禁止在调试日志中打印Token原文。""",
    "ops_secret_rotation.txt": """密钥与令牌轮换规范
Bearer Token签名密钥与数据库访问凭证每90天轮换一次。生产环境禁止使用示例默认密钥，必须通过KMS或环境变量注入。""",
    "ops_canary_metrics.txt": """金丝雀灰度核心观测指标
灰度阶段重点对比基线组与实验组的P95/P99延迟、HTTP 5xx比例、线程池队列长度与GC耗时分布。""",
    "ops_cmdb_sync.txt": """CMDB服务树同步机制
服务元数据（所属业务线、负责人、环境、SLA等级）每5分钟从发布系统同步至CMDB，变更窗口前会锁定静态标签。""",
    "ops_backup_drill.txt": """容灾备份与定期演练规范
核心数据库每日凌晨进行全量快照备份并每季度开展一次跨可用区故障演练，演练结果需归档至基础架构知识库。""",
    "ops_capacity_plan.txt": """大促容量评估流程
各业务线需在大促前30天提交峰值QPS预测与压测报告，基础设施团队据此预留弹性计算节点与连接池配额。""",
    "ops_container_image.txt": """容器镜像安全扫描规范
所有上线镜像必须通过CVE高危漏洞扫描并带有不可变摘要标签，禁止在生产Deployment中使用latest标签。""",
    "ops_tracing_sampling.txt": """分布式链路追踪采样配置
生产环境正常请求默认按1%比例采样，报错请求（HTTP>=500或慢请求>1s）按100%全量采集。""",
    "ops_slo_budget.txt": """服务SLO与错误预算说明
P0核心服务月度可用性SLO为99.99%，当月度错误预算消耗超过50%时，自动收紧该服务的常规发布审批门禁。""",
    "ops_incident_severity.txt": """线上故障定级标准
P0级指核心资金/交易链路不可用超过5分钟；P1级指部分非核心功能受损；P2级指单机异常或预发环境告警。""",
    "ops_rbac_overview.txt": """平台RBAC角色权限矩阵
平台角色分为operator（发起与自确认低危变更）、approver（四眼复核高危单）、knowledge_admin（维护Runbook）与admin（全局管理员）。""",
    "ops_terraform_state.txt": """基础设施即代码（IaC）状态锁说明
底层VPC与云主机资源变更通过Terraform管理，每次Apply前自动获取远端状态锁以防止多人并发修改覆盖。""",
    "ops_k8s_probes.txt": """容器存活与就绪探针配置标准
所有微服务必须配置/health（liveness）与/ready（readiness）探针，避免依赖未初始化完成即接入线上流量。""",
    "ops_network_acl.txt": """生产网段访问控制清单
预发环境与生产环境网络物理隔离，跨网段调用必须经过专用网关并启用双向mTLS身份校验。""",
    "ops_db_read_replica.txt": """数据库只读副本路由策略
报表与对账类只读查询统一路由至只读副本，主库仅承载强一致性写入与核心事务读取。""",
    "ops_alert_fatigue.txt": """告警降噪与阈值治理原则
连续3个月零真实故障的静态阈值告警应下线或调整灵敏度，避免值班人员因告警疲劳漏判真实P0事件。""",
    "ops_incident_bridge.txt": """重大故障应急会议室规范
P0故障触发后5分钟内自动拉起线上应急会议，由Incident Commander统筹排查进度并指定专人对外同步状态。""",
    "ops_dependency_map.txt": """强弱依赖治理与降级开关
核心链路必须梳理强弱依赖清单，弱依赖超时应在100ms内快速失败并走本地兜底逻辑，不得拖垮主线程。""",
    "ops_api_rate_limit.txt": """网关限流与熔断参数配置
令牌桶限流规则支持按租户ID与接口路径下发，突发流量超过阈值200%时触发快速失败并返回HTTP 429。""",
    "ops_load_balancer.txt": """负载均衡健康检查机制
七层负载均衡器每3秒探测一次后端实例/ready端口，连续3次失败自动摘除节点，恢复后需连续2次成功重新挂载。""",
    "ops_cron_job_guard.txt": """分布式定时任务防重规范
所有离线调度任务必须配置分布式锁与幂等时间窗，防止实例重启或脑裂时重复跑批。""",
    "ops_disk_cleanup.txt": """宿主机磁盘清理与日志轮转
容器运行时与业务日志开启按大小与天数双维度轮转，磁盘水位超过80%自动触发归档清理脚本。""",
    "ops_chaos_testing.txt": """混沌工程注入规范
生产环境仅允许在指定演练窗口对非峰值时段服务注入受控网络延迟故障，必须预先配置一键熔断回退开关。""",
    "ops_proxy_timeout.txt": """服务间RPC超时传递规范
上游调用超时时间必须大于下游超时之和，避免下游仍在重试而上游已断开导致资源浪费与雪崩放大。""",
    "ops_sql_review.txt": """SQL上线审核规范
所有DDL与大表DML必须经过自动化SQL审核，禁止出现无索引全表扫描或长时间锁表语句。""",
    "ops_config_center.txt": """配置中心动态推送规范
配置中心支持按环境与灰度IP分组下发配置，重大阈值调整需保留上一版本快照以便一键回滚。""",
    "ops_dns_ttl.txt": """内网域名TTL设置建议
高频切换流量的微服务内网域名TTL建议设置为5至10秒，兼顾解析缓存效率与切流收敛速度。""",
    "ops_thread_pool.txt": """异步线程池隔离规范
不同核心程度的下游调用必须使用独立线程池或信号量隔离，防止单一慢接口耗尽全服务工作线程。""",
    "ops_redis_eviction.txt": """缓存淘汰策略说明
纯缓存Redis实例统一配置allkeys-lru策略；涉及分布式锁与会话状态的实例严禁开启数据自动淘汰。""",
    "ops_grpc_keepalive.txt": """gRPC长连接保活配置
内网微服务间gRPC长连接建议开启Keepalive心跳探测，避免空闲连接被中间NAT或防火墙静默断开。""",
    "ops_feature_flag.txt": """特性开关（Feature Flag）治理
新功能上线必须包裹特性开关，出现异常时可在10秒内通过关闭开关降级，无需重新打包部署。""",
    "ops_k8s_pdb.txt": """Pod中断预算（PDB）配置规范
有状态或核心无状态服务必须配置PodDisruptionBudget，确保节点维护驱逐时至少保留70%可用副本。""",
    "ops_k8s_hpa.txt": """水平自动扩缩容（HPA）冷却窗口
HPA扩容冷却窗口设为60秒，缩容冷却窗口设为300秒，防止流量毛刺引发副本频繁震荡。""",
    "ops_oom_cgroup.txt": """容器内存Cgroup限制说明
Java/Go/Python服务需显式配置堆内存或GC目标上限低于容器Memory Limit的80%，预留PageCache与栈空间。""",
    "ops_vault_access.txt": """凭据管理系统访问审计
所有读取生产数据库凭据或第三方API密钥的操作均记录操作人、租户、工单号与调用时间戳。""",
    "ops_vpn_bastion.txt": """堡垒机与零信任接入规范
研发排查问题统一通过零信任堡垒机认证接入，操作全程录屏与命令审计，不支持直连生产节点SSH。""",
    "ops_ssl_cipher.txt": """网关TLS加密套件基线
对外网关仅支持TLS 1.2与TLS 1.3协议，禁用弱加密套件与不安全重协商。""",
    "ops_kafka_partition.txt": """消息队列分区规划原则
新增Topic分区数应根据目标峰值吞吐与单分区消费能力评估，上线后原则上只增不减。""",
    "ops_es_shard.txt": """日志检索Elasticsearch分片规范
单分片大小控制在20GB至40GB之间，超过30天的冷索引自动迁移至对象存储归档。""",
    "ops_prometheus_alert.txt": """Prometheus告警规则编写规范
告警表达式必须包含for持续时间窗口与清晰的summary/runbook_url注解，禁止无持续期的瞬时抖动告警。""",
    "ops_grafana_folder.txt": """监控看板权限隔离规范
不同业务线的Grafana看板按租户目录隔离，跨团队只读共享需由平台管理员审批。""",
    "ops_cicd_pipeline.txt": """CI/CD流水线门禁说明
代码合入主干前必须通过静态语法检查、核心安全单测与构建产物签名校验。""",
    "ops_artifact_repo.txt": """制品库版本管理规范
正式发布包采用语义化版本号且禁止覆盖同版本Tag，确保任意历史版本可精确回滚复现。""",
    "ops_db_migration.txt": """向后兼容数据库迁移规范
表结构变更遵循Expand-and-Contract模式，确保回滚旧版本代码时新字段不会导致反序列化报错。""",
    "ops_canary_header.txt": """全链路灰度流量染色规范
灰度测试流量通过HTTP请求头x-ops-canary透传，中间件与消息队列消费端需识别染色标签。""",
    "ops_deadlock_check.txt": """数据库死锁排查指引
遇到高并发更新死锁时，首先检查多表更新加锁顺序是否一致，并在应用层缩短事务持锁时间。""",
    "ops_tcp_backlog.txt": """Linux内核网络调优基线
高并发网关容器宿主机需调优somaxconn与tcp_max_syn_backlog，防止突发建连队列溢出丢包。""",
    "ops_ntp_sync.txt": """服务器时钟同步基线
全网节点通过内网NTP服务器同步时钟，时间偏差超过500ms将触发时钟偏移告警。""",
    "ops_sre_review.txt": """变更评审会（CAB）机制
每周四下午召开高危架构变更评审会，评审跨团队底层组件升级与机房迁移方案。""",
    "ops_error_codes.txt": """内部微服务统一错误码规范
4xx段代表客户端参数或权限拒绝（不重试）；5xx段代表服务端瞬时或内部故障（可按幂等策略限次重试）。""",
    "ops_chaos_report.txt": """演练报告归档规范
每次故障演练结束后需输出恢复耗时（RTO）、观测盲区与监控告警命中率评估。""",
    "ops_cost_tagging.txt": """云资源标签归属规范
所有容器集群与数据库实例必须打齐tenant、service_id与tier标签，便于故障定界与资源审计。""",
    "ops_gateway_cors.txt": """控制台跨域与安全响应头基线
管理后台统一启用严格CORS白名单与CSP策略，禁止任意来源脚本注入。""",
    "ops_sqlite_wal.txt": """轻量持久化WAL并发配置说明
单机嵌入式SQLite服务必须开启WAL模式与busy_timeout，并通过独立keeper连接钉住shm文件避免首写竞争。""",
    "ops_mcp_integration.txt": """IDE MCP运维工具接入规范
研发可在支持MCP协议的IDE或CLI中配置Bearer Token接入ChangeOps工具集，写操作仅创建待审批工单。""",
    "ops_webhook_retry.txt": """Webhook回调重试退避策略
外部事件推送失败时采用指数退避重试，接收端必须校验事件ID幂等与时间戳防重放。""",
    "ops_service_mesh.txt": """服务网格Sidecar升级规范
Istio/Envoy数据面升级采用分可用区金丝雀滚动重启，避免全集群长连接同时中断。""",
    "ops_object_storage.txt": """对象存储跨区容灾说明
重要归档文件与知识库原始PDF附件开启同城冗余与跨区异步复制保护。""",
    "ops_quota_alert.txt": """API调用额度与预算熔断规范
Agent推理网关配置单轮模型调用次数、工具次数与超时时间预算，防止异常死循环耗尽调用额度。""",
    "ops_pii_audit.txt": """敏感数据访问审计周期
安全团队每月抽检一次JIT临时提权查询审计日志，核查是否存在超范围查询行为。""",
    "ops_release_notes.txt": """版本发布说明（Release Notes）模板
每次生产发布需填写变更摘要、关联需求/故障单、回滚预案编号与验证负责人。""",
    "ops_health_vs_ready.txt": """存活探针与就绪探针职责划分
liveness仅检查进程存活不查外部依赖，防止依赖抖动引发级联重启；readiness负责检查数据库与向量库就绪状态。""",
    "ops_incident_comms.txt": """故障对外通告模板规范
故障影响面确认后，需使用中性准确的事实描述通知受影响业务方，避免在根因确认前做绝对化承诺。""",
    "ops_load_shedding.txt": """过载保护与自适应限流说明
当服务队列排队耗时超过SLA阈值50%时，入口网关自动开启CoDel过载丢包保护核心流量。""",
    "ops_memory_leak.txt": """内存泄漏现场保留规范
执行回滚或重启止血前，如条件允许建议先对其中一个异常Pod触发内存快照导出再销毁实例。""",
    "ops_slow_sql_kill.txt": """超长慢查询阻断规范
执行时间超过30秒的非离线分析SQL将由数据库代理层自动告警并阻断，防止拖垮主库IO。""",
    "ops_blue_green.txt": """蓝绿发布切流回退说明
蓝绿架构下回滚只需将网关权重切回旧版本集群，切回后旧集群仍需保留至少2小时以便二次比对。""",
    "ops_token_scope.txt": """多租户令牌作用域约束
用户登录令牌内嵌tenant与roles声明，服务端严格禁止接口入参覆盖或伪造租户归属。""",
    "ops_bm25_cache.txt": """混合检索缓存一致性规范
知识库增删或重建索引后必须刷新内存BM25语料版本快照，保证向量与关键词两路检索视图一致。""",
    "ops_eval_isolation.txt": """离线评测数据隔离规范
所有自动化回归与安全评测必须使用临时隔离数据库与独立索引目录，严禁污染线上运行态数据。""",
    "ops_reconcile_job.txt": """异步对账补偿任务调度规范
后台对账脚本每分钟扫描处于approved或executing的超时工单，携带原始幂等键安全重放执行结果。""",
    "ops_cache_penetration.txt": """缓存穿透防护规范
针对恶意查询不存在的服务ID或热点Key，接口层使用布隆过滤器或短时防重空值缓存拦截。""",
    "ops_circuit_breaker.txt": """熔断器半开探测机制
下游故障触发熔断后进入30秒冷却期，随后进入半开状态放行少量探测请求验证恢复情况。""",
    "ops_schema_migration.txt": """增量字段迁移兼容性原则
新增SQLite或关系表列时必须提供向后兼容默认值并在启动初始化阶段执行幂等ALTER检查。""",
    "ops_k8s_eviction.txt": """节点资源驱逐阈值配置
Kubelet配置memory.available<500Mi与nodefs.available<10%触发Pod驱逐，优先保留P0核心服务。""",
    "ops_dns_cache.txt": """本地DNS缓存部署说明
高QPS微服务集群统一部署NodeLocal DNSCache，将UDP解析转为TCP上联避免conntrack丢包。""",
    "ops_log_sampling.txt": """高并发访问日志采样规范
网关AccessLog在高峰期对200正常状态码支持10%动态采样，对非200响应保持100%全量落盘。""",
    "ops_cert_monitor.txt": """证书过期巡检任务说明
每日定时巡检所有内外网域名TLS证书到期时间，剩余30天、14天、7天分别发送分级提醒。""",
    "ops_canary_rollback.txt": """灰度阶段自动回滚触发条件
灰度实例5xx错误率高于基线3倍且持续2分钟时，监控联动发布系统自动冻结放量并提示回滚。""",
    "ops_iam_principle.txt": """最小权限（Least Privilege）授权原则
默认不授予任何跨业务线写权限，临时提权必须指定具体目标服务、只读范围与自动过期时间。""",
    "ops_four_eyes.txt": """四眼原则（Separation of Duties）合规要求
任何高风险生产变更的发起人与最终批准人必须为同一租户下的不同实名账号，系统拦截自批返回403。""",
    "ops_queue_backpressure.txt": """异步索引队列背压保护
文档上传解析任务统一投递Celery队列执行，Broker不可用时自动降级为进程内后台线程保护主服务可用性。""",
    "ops_evidence_gate.txt": """防幻觉证据门控策略
Runbook检索返回内容后必须经结构化证据核查确认原文依据充分，缺失依据时一律明确拒答。""",
    "ops_replan_dag.txt": """多服务编排局部重规划机制
当多任务DAG中某一待审批分支参数修改时，仅失效受影响分支及下游步骤，已执行完成的变更保持原事务不变。""",
    "ops_snapshot_drift.txt": """现场状态漂移（State Drift）拦截机制
当CMDB收到更新版本的发布流水事件时，自动递增现场版本并使基于旧现场的待复核结论失效。""",
    "ops_jit_audit.txt": """JIT临时提权审计回溯要求
所有临时只读查询会话结束后需保留工单审批链、操作人与脱敏查询摘要，方便安全合规抽查。""",
    "ops_multi_tenant.txt": """多业务线租户物理隔离原则
知识库文档通过tenant元数据前置过滤，确保不同业务线的私有Runbook与SLA条款在检索阶段即完全隔离。""",
    "ops_graceful_shutdown.txt": """服务优雅停机规范
收到SIGTERM信号后先将/ready标记摘流，等待在途请求与数据库事务收尾完成后再退出进程。""",
    "ops_timeout_budget.txt": """Agent单轮执行预算保护
单轮对话限制最大模型调用10次、工具调用16次与图级40步递归上限，超限返回可读状态说明。""",
    "ops_cold_start.txt": """本地Embedding模型离线加载规范
推理节点预缓存bge-small-zh-v1.5并在启动导入前设置HF_HUB_OFFLINE=1，避免外网校验超时拖慢启动。""",
    "ops_incident_tags.txt": """告警标签标准化规范
每条监控告警必须携带tenant_id、service_id、cluster_code与severity字段，确保自动关联Runbook与服务树。""",
}

# 25 篇结构高度相似的服务 Runbook 卡（与 service_catalog.txt 里的“服务编号001”形成实体编号竞争，
# 用于验证纯向量容易混淆编号而 BM25 + RRF 混合召回能精确命中）
for idx in range(4, 29):
    code = f"{idx:03d}"
    DOCS[f"runbook_svc_{code}.txt"] = (
        f"核心服务与组件 Runbook 卡片（服务编号{code}）\n\n"
        f"服务编号{code}：基础支撑微服务组件 SVC-{code}，P2 级，"
        f"staging 单副本 QPS 上限 {60 + idx}，回滚 RTO 为 {(idx % 5) + 3} 分钟，"
        f"默认并发上限 {80 + idx * 2}。变更前需核对最近一次配置快照与健康探针。"
    )


def main() -> None:
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in DOCS.items():
        (KNOWLEDGE_DIR / filename).write_text(content.strip() + "\n", encoding="utf-8")
    print(f"已写入 {len(DOCS)} 篇 Runbook/运维知识库文档到 {KNOWLEDGE_DIR}")


if __name__ == "__main__":
    main()
