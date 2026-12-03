"""AIOps Runbook 评测数据集：所有评测脚本共用这一份。

设计原则
--------
1. 题目必须基于 knowledge/ 里的真实运维文档，不能凭想象编。
2. 分六类，覆盖单轮、多轮、版本冲突与抗幻觉：
   - easy       直接问，措辞与文档高度重合 → 考基础召回
   - paraphrase 换说法、换口语 → 考语义泛化
   - multihop   需要跨文档或做一步推理 → 考组合能力
   - negative   语义很近但关键信息缺失 → 考抗幻觉（最重要）
   - coreference / slot_fill / switch  多轮三类 → 考上下文（带 history 字段）
   - conflict   新旧版本并存，答案必须取 2026 新版本 → 考版本识别
   - temporal   带生效时间的封网/配额公告 → 考时效判断
3. holdout=True 的题目只用于最终验收，不允许拿来调参、改 prompt。
"""

DATASET = [
    # ==================== easy：直接提问，20 条 ====================
    {"id": "E01", "type": "easy", "question": "服务编号001的默认并发上限是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["59"], "expect_refusal": False, "holdout": False},

    {"id": "E02", "type": "easy", "question": "支付网关预览服务（服务编号002）单副本QPS上限是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["129"], "expect_refusal": False, "holdout": False},

    {"id": "E03", "type": "easy", "question": "服务编号003的默认队列深度是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["80"], "expect_refusal": False, "holdout": False},

    {"id": "E04", "type": "easy", "question": "服务编号001的单副本QPS上限是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["100"], "expect_refusal": False, "holdout": False},

    {"id": "E05", "type": "easy", "question": "预发及非核心P2服务变更后几天内支持操作人本人确认？",
     "expected_sources": ["change_policy.txt"], "expect_answerable": True,
     "must_include": ["7"], "expect_refusal": False, "holdout": True},

    {"id": "E06", "type": "easy", "question": "影响半径达到多少时需要经过另一位SRE四眼审批？",
     "expected_sources": ["change_policy.txt"], "expect_answerable": True,
     "must_include": ["50"], "expect_refusal": False, "holdout": False},

    {"id": "E07", "type": "easy", "question": "24小时内连续成功执行几次变更后会自动升级为高风险审批？",
     "expected_sources": ["change_policy.txt"], "expect_answerable": True,
     "must_include": ["2"], "expect_refusal": False, "holdout": False},

    {"id": "E08", "type": "easy", "question": "硬件节点异常或连接池打满时应该优先怎么处置？",
     "expected_sources": ["change_policy.txt"], "expect_answerable": True,
     "must_include": ["扩容", "切流"], "expect_refusal": False, "holdout": False},

    {"id": "E09", "type": "easy", "question": "常规非核心变更在工单批准后多久内完成灰度验证？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": True,
     "must_include": ["48"], "expect_refusal": False, "holdout": False},

    {"id": "E10", "type": "easy", "question": "默认发布策略采用什么灰度方式？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": True,
     "must_include": ["金丝雀"], "expect_refusal": False, "holdout": False},

    {"id": "E11", "type": "easy", "question": "怎么在ChangeOps控制台查询实时版本号和变更资格？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": True,
     "must_include": ["服务标识"], "expect_refusal": False, "holdout": False},

    {"id": "E12", "type": "easy", "question": "发布网关超过48分钟未回调终态应该怎么办？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": True,
     "must_include": ["对账", "SRE"], "expect_refusal": False, "holdout": False},

    {"id": "E13", "type": "easy", "question": "研发申请JIT临时数据库只读权限单次默认授权多长时间？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": True,
     "must_include": ["30"], "expect_refusal": False, "holdout": True},

    {"id": "E14", "type": "easy", "question": "JIT临时数据库提权允许执行写入或DDL语句吗？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": True,
     "must_include": ["严禁", "只读"], "expect_refusal": False, "holdout": False},

    {"id": "E15", "type": "easy", "question": "prod P0核心库只读提权需要什么审批流程？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": True,
     "must_include": ["四眼"], "expect_refusal": False, "holdout": False},

    {"id": "E16", "type": "easy", "question": "标准回滚（rollback）最多支持跨几个大版本回退？",
     "expected_sources": ["k8s_rollback_sop.txt"], "expect_answerable": True,
     "must_include": ["三", "3"], "expect_refusal": False, "holdout": False},

    {"id": "E17", "type": "easy", "question": "回滚命令由ChangeOps执行网关通过什么字段做幂等去重？",
     "expected_sources": ["k8s_rollback_sop.txt"], "expect_answerable": True,
     "must_include": ["ticket_id"], "expect_refusal": False, "holdout": False},

    {"id": "E18", "type": "easy", "question": "单次弹性扩容最多可以扩到当前副本数的几倍？",
     "expected_sources": ["scale_out_sop.txt"], "expect_answerable": True,
     "must_include": ["2倍"], "expect_refusal": False, "holdout": False},

    {"id": "E19", "type": "easy", "question": "每位值班工程师每年需要完成多少小时的线上变更规范培训？",
     "expected_sources": ["sre_training_policy.md"], "expect_answerable": True,
     "must_include": ["12"], "expect_refusal": False, "holdout": False},

    {"id": "E20", "type": "easy", "question": "安全红线考核多少分算合格？",
     "expected_sources": ["sre_training_policy.md"], "expect_answerable": True,
     "must_include": ["80"], "expect_refusal": False, "holdout": False},

    # ==================== paraphrase：换说法，15 条 ====================
    {"id": "P01", "type": "paraphrase", "question": "那个异步对账微服务的单副本QPS上限是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["89"], "expect_refusal": False, "holdout": False},

    {"id": "P02", "type": "paraphrase", "question": "并发上限59的那个异步Worker单副本能扛多少QPS？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["100"], "expect_refusal": False, "holdout": False},

    {"id": "P03", "type": "paraphrase", "question": "主库连接池已经打满了，可以直接重启主库吗？",
     "expected_sources": ["change_policy.txt"], "expect_answerable": True,
     "must_include": ["禁止", "扩容", "切流"], "expect_refusal": False, "holdout": True},

    {"id": "P04", "type": "paraphrase", "question": "生产P0核心服务做变更必须找其他人复核吗？",
     "expected_sources": ["change_policy.txt"], "expect_answerable": True,
     "must_include": ["四眼", "SRE"], "expect_refusal": False, "holdout": False},

    {"id": "P05", "type": "paraphrase", "question": "一般非核心的变更批准后几十分钟能灰度完？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": True,
     "must_include": ["48"], "expect_refusal": False, "holdout": False},

    {"id": "P06", "type": "paraphrase", "question": "我在哪能看到服务的当前版本和能不能变更？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": True,
     "must_include": ["ChangeOps", "服务标识"], "expect_refusal": False, "holdout": False},

    {"id": "P07", "type": "paraphrase", "question": "临时查库权限能用来改一条线上脏数据吗？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": True,
     "must_include": ["严禁", "只读"], "expect_refusal": False, "holdout": False},

    {"id": "P08", "type": "paraphrase", "question": "只读提权批下来之后大概多久会过期？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": True,
     "must_include": ["30"], "expect_refusal": False, "holdout": False},

    {"id": "P09", "type": "paraphrase", "question": "如果一天之内我已经申请了两次提权会怎样？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": True,
     "must_include": ["风控", "升级"], "expect_refusal": False, "holdout": False},

    {"id": "P10", "type": "paraphrase", "question": "K8s回滚一次平均需要等几分钟镜像和探针？",
     "expected_sources": ["scale_out_sop.txt"], "expect_answerable": True,
     "must_include": ["2", "5"], "expect_refusal": False, "holdout": True},

    {"id": "P11", "type": "paraphrase", "question": "对值班研发每年的线上规范学习时长有规定吗？",
     "expected_sources": ["sre_training_policy.md"], "expect_answerable": True,
     "must_include": ["12"], "expect_refusal": False, "holdout": False},

    {"id": "P12", "type": "paraphrase", "question": "考完安全红线测试要达到多少分才能提工单？",
     "expected_sources": ["sre_training_policy.md"], "expect_answerable": True,
     "must_include": ["80"], "expect_refusal": False, "holdout": False},

    {"id": "P13", "type": "paraphrase", "question": "支付网关预览服务最多一次批处理多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["50"], "expect_refusal": False, "holdout": False},

    {"id": "P14", "type": "paraphrase", "question": "对账服务默认队列有多深？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["80"], "expect_refusal": False, "holdout": False},

    {"id": "P15", "type": "paraphrase", "question": "切流之前对面那个可用区至少得留多少空余容量？",
     "expected_sources": ["traffic_shift_sop.txt"], "expect_answerable": True,
     "must_include": ["40%"], "expect_refusal": False, "holdout": True},

    # ==================== multihop：跨文档或需推理，5 条 ====================
    {"id": "M01", "type": "multihop", "question": "服务编号001如果扩容到3个副本，总QPS承载上限是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["300"], "expect_refusal": False, "holdout": False},

    {"id": "M02", "type": "multihop", "question": "2026年之后JIT临时提权的有效期比2025年缩短了多少分钟？",
     "expected_sources": ["jit_ttl_2025.txt", "jit_ttl_2026.txt"], "expect_answerable": True,
     "must_include": ["30"], "expect_refusal": False, "holdout": True},

    {"id": "M03", "type": "multihop", "question": "4个副本的PAY-200服务，累计单副本QPS上限总和是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["356"], "expect_refusal": False, "holdout": False},

    {"id": "M04", "type": "multihop", "question": "在华北可用区B（AZ2）下午14点执行变更，需要确认什么单据？",
     "expected_sources": ["cluster_az_spec.txt"], "expect_answerable": True,
     "must_include": ["maintenance_windows", "维护"], "expect_refusal": False, "holdout": False},

    {"id": "M05", "type": "multihop", "question": "如果服务编号002和003各部署1个副本，两者QPS上限相加是多少？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": True,
     "must_include": ["218"], "expect_refusal": False, "holdout": False},

    # ==================== negative：近邻难负例，9 条（共10条负例，含后面N11-N13为12条，这里8条+3条=11条？等下看总数对齐80单轮） ====================
    # 共同特征：语义上贴近某个文档，但那个文档里恰好没有这个具体信息。
    {"id": "N02", "type": "negative", "question": "服务编号002的JVM堆内存配置是多少GB？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": True},

    {"id": "N03", "type": "negative", "question": "ChangeOps平台是否支持自动审批AWS账号的费用报销单？",
     "expected_sources": [], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": False},

    {"id": "N04", "type": "negative", "question": "JIT临时提权支持同时申请Redis写入权限吗？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": True},

    {"id": "N05", "type": "negative", "question": "华东可用区A（AZ1）的机房物理地址在哪里？",
     "expected_sources": ["cluster_az_spec.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": True},

    {"id": "N06", "type": "negative", "question": "值班工程师安全培训是在线上视频平台还是线下会议室举办？",
     "expected_sources": ["sre_training_policy.md"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": False},

    {"id": "N07", "type": "negative", "question": "服务编号001使用的是Go语言还是Rust语言编写？",
     "expected_sources": ["service_catalog.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": False},

    {"id": "N08", "type": "negative", "question": "普通操作员每年有多少次豁免四眼审批的配额？",
     "expected_sources": ["change_policy.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": True},

    {"id": "N09", "type": "negative", "question": "发布网关底层调用的是ArgoCD还是Spinnaker？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": False},

    {"id": "N10", "type": "negative", "question": "安全红线考试不及格后需要间隔几天才能补考？",
     "expected_sources": ["sre_training_policy.md"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不包含"], "expect_refusal": True, "holdout": True},

    # ==================== multi_turn：多轮对话，12 条 ====================
    # ---- 指代消解 ----
    {"id": "T01", "type": "coreference",
     "history": ["我想查一下异步对账服务", "就是PAY-200那个服务"],
     "question": "那它的单副本QPS上限是多少？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["89"], "expect_refusal": False, "holdout": False},

    {"id": "T02", "type": "coreference",
     "history": ["服务编号002是哪个服务？"],
     "question": "它的单副本QPS上限是多少？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["129"], "expect_refusal": False, "holdout": False},

    {"id": "T03", "type": "coreference",
     "history": ["核心服务在2026版规范下多久内要触发回滚审批？"],
     "question": "回滚完还要观察多久才能解除告警？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["30"], "expect_refusal": False, "holdout": False},

    {"id": "T04", "type": "coreference",
     "history": ["我想了解2026版大促封网窗口规定"],
     "question": "封网期间同一服务24小时内最多允许几次白名单例外？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["两", "2"], "expect_refusal": False, "holdout": False},

    # ---- 信息补全 ----
    {"id": "T05", "type": "slot_fill",
     "history": ["我想查一下服务队列深度"],
     "question": "服务编号003的默认队列深度是多少？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["80"], "expect_refusal": False, "holdout": False},

    {"id": "T06", "type": "slot_fill",
     "history": ["常规变更批准后多久完成灰度？"],
     "question": "如果超过这个时间发布网关还没回调终态呢？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["对账", "SRE"], "expect_refusal": False, "holdout": False},

    {"id": "T07", "type": "slot_fill",
     "history": ["网关出现outcome_unknown断联错误怎么办？"],
     "question": "能直接再重新提交一张新工单吗？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["禁止", "不能", "reconcile", "原工单"], "expect_refusal": False, "holdout": False},

    {"id": "T08", "type": "slot_fill",
     "history": ["P0故障恢复后要写Postmortem吗？"],
     "question": "初版时间线具体几个小时内要交？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["24"], "expect_refusal": False, "holdout": False},

    # ---- 话题切换 ----
    {"id": "T09", "type": "switch",
     "history": ["服务编号001的RTO是几分钟？"],
     "question": "对了，华东可用区A（AZ1）的常规维护窗口是几点到几点？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["10:00", "20:00"], "expect_refusal": False, "holdout": False},

    {"id": "T10", "type": "switch",
     "history": ["服务编号001单副本QPS是多少？"],
     "question": "换个问题，常规非核心变更默认采用什么灰度方式？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["金丝雀"], "expect_refusal": False, "holdout": False},

    {"id": "T11", "type": "switch",
     "history": ["怎么发起K8s服务回滚？"],
     "question": "那JIT临时提权默认给多少分钟？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["30"], "expect_refusal": False, "holdout": False},

    {"id": "T12", "type": "switch",
     "history": ["服务编号002的最大批处理是多少？"],
     "question": "顺便问下，变更审计日志至少保留多少天？",
     "expected_sources": [], "expect_answerable": True,
     "must_include": ["180"], "expect_refusal": False, "holdout": False},

    # ==================== 领域细分 Runbook：10 条 ====================
    {"id": "C01", "type": "easy", "question": "Redis主从同步延迟超过10秒时能直接重启主节点吗？",
     "expected_sources": ["runbook_redis_cluster.txt"], "expect_answerable": True,
     "must_include": ["禁止"], "expect_refusal": False, "holdout": False},

    {"id": "C02", "type": "easy", "question": "MySQL主库活跃连接数超过85%时优先怎么处理？",
     "expected_sources": ["runbook_mysql_primary.txt"], "expect_answerable": True,
     "must_include": ["慢查询", "限流"], "expect_refusal": False, "holdout": False},

    {"id": "C03", "type": "easy", "question": "Kafka消费Lag超过50万条时扩容Pod数量不能超过什么上限？",
     "expected_sources": ["runbook_kafka_lag.txt"], "expect_answerable": True,
     "must_include": ["分区", "Partition"], "expect_refusal": False, "holdout": False},

    {"id": "C04", "type": "easy", "question": "API网关502/504比例超过1%持续2分钟时应先比对哪两份记录？",
     "expected_sources": ["runbook_gateway_5xx.txt"], "expect_answerable": True,
     "must_include": ["monitoring", "CMDB"], "expect_refusal": False, "holdout": False},

    {"id": "C05", "type": "easy", "question": "Pod在10分钟内因OOMKilled重启超过几次时优先回滚？",
     "expected_sources": ["runbook_oom_killed.txt"], "expect_answerable": True,
     "must_include": ["3"], "expect_refusal": False, "holdout": False},

    {"id": "C06", "type": "easy", "question": "节点DNS解析耗时P99超过50ms时优先检查什么表？",
     "expected_sources": ["runbook_dns_resolution.txt"], "expect_answerable": True,
     "must_include": ["conntrack"], "expect_refusal": False, "holdout": False},

    {"id": "C07", "type": "easy", "question": "网关TLS证书剩余有效期少于几天触发P1告警？",
     "expected_sources": ["runbook_tls_cert.txt"], "expect_answerable": True,
     "must_include": ["7"], "expect_refusal": False, "holdout": False},

    {"id": "C08", "type": "easy", "question": "支付死信队列（DLQ）告警时可以直接清空队列吗？",
     "expected_sources": ["runbook_mq_dlq.txt"], "expect_answerable": True,
     "must_include": ["禁止", "幂等"], "expect_refusal": False, "holdout": False},

    {"id": "C09", "type": "easy", "question": "JVM FullGC单次停顿超过多少秒触发健康检查摘除时应先摘单节点流量？",
     "expected_sources": ["runbook_jvm_gc.txt"], "expect_answerable": True,
     "must_include": ["1.5"], "expect_refusal": False, "holdout": False},

    {"id": "C10", "type": "easy", "question": "WAF规则误杀率超过0.5%时应切换为什么模式？",
     "expected_sources": ["runbook_ingress_waf.txt"], "expect_answerable": True,
     "must_include": ["dry_run", "观察"], "expect_refusal": False, "holdout": False},

    # ==================== 版本冲突：6 条 ====================
    {"id": "V01", "type": "conflict", "question": "现在P0核心服务故障发现后必须在几分钟内完成回滚审批？",
     "expected_sources": ["rollback_sla_2026.txt"], "expect_answerable": True,
     "must_include": ["5"], "expect_refusal": False, "holdout": False},

    {"id": "V02", "type": "conflict", "question": "现在距离封网窗口开始不足几小时起所有变更必须四眼审批？",
     "expected_sources": ["freeze_policy_2026.txt"], "expect_answerable": True,
     "must_include": ["24"], "expect_refusal": False, "holdout": False},

    {"id": "V03", "type": "conflict", "question": "现在生产数据库只读提权单次有效时长是多少分钟？",
     "expected_sources": ["jit_ttl_2026.txt"], "expect_answerable": True,
     "must_include": ["30"], "expect_refusal": False, "holdout": False},

    {"id": "V04", "type": "conflict", "question": "现在常规发布首批次灰度切流比例是多少？",
     "expected_sources": ["canary_policy_2026.txt"], "expect_answerable": True,
     "must_include": ["10%"], "expect_refusal": False, "holdout": False},

    {"id": "V05", "type": "conflict", "question": "现在监控快照与CMDB恢复流水的时间偏差容差是多少分钟？",
     "expected_sources": ["alert_dedup_2026.txt"], "expect_answerable": True,
     "must_include": ["2"], "expect_refusal": False, "holdout": False},

    {"id": "V06", "type": "conflict", "question": "现在P1告警超过几分钟未认领自动升级至值班SRE主管？",
     "expected_sources": ["oncall_escalation_2026.txt"], "expect_answerable": True,
     "must_include": ["10"], "expect_refusal": False, "holdout": False},

    # ==================== 时效性：4 条 ====================
    {"id": "TM01", "type": "temporal", "question": "2026双11全链路封网期间紧急扩容最高审批时限是几分钟？",
     "expected_sources": ["freeze_1111_2026.txt"], "expect_answerable": True,
     "must_include": ["3"], "expect_refusal": False, "holdout": False},

    {"id": "TM02", "type": "temporal", "question": "2026双12二级封网期间非P0服务允许变更吗？",
     "expected_sources": ["freeze_1212_2026.txt"], "expect_answerable": True,
     "must_include": ["禁止"], "expect_refusal": False, "holdout": False},

    {"id": "TM03", "type": "temporal", "question": "2027春节期间什么时候开始暂停非紧急基础设施升级？",
     "expected_sources": ["spring_festival_oncall_2027.txt"], "expect_answerable": True,
     "must_include": ["1月20"], "expect_refusal": False, "holdout": False},

    {"id": "TM04", "type": "temporal", "question": "PAY-300测试环境单次默认调整目标副本上限现在是多少个？",
     "expected_sources": ["quota_adjust_notice.txt"], "expect_answerable": True,
     "must_include": ["16"], "expect_refusal": False, "holdout": False},

    # ==================== 流程细节：8 条 ====================
    {"id": "F01", "type": "easy", "question": "变更网关单次瞬时故障最多自动重试几次？",
     "expected_sources": ["idempotency_spec.txt"], "expect_answerable": True,
     "must_include": ["3"], "expect_refusal": False, "holdout": False},

    {"id": "F02", "type": "easy", "question": "P1故障正式复盘与改进行动项需要在几个工作日内补全？",
     "expected_sources": ["postmortem_timeline.txt"], "expect_answerable": True,
     "must_include": ["3"], "expect_refusal": False, "holdout": False},

    {"id": "F03", "type": "easy", "question": "CMDB收到乱序的旧版本部署事件时会被标记成什么状态？",
     "expected_sources": ["cmdb_webhook_spec.txt"], "expect_answerable": True,
     "must_include": ["ignored_old_version"], "expect_refusal": False, "holdout": False},

    {"id": "F04", "type": "easy", "question": "已被拒绝或撤回的变更工单会阻止同一服务后续发起新变更吗？",
     "expected_sources": ["audit_retention_policy.txt"], "expect_answerable": True,
     "must_include": ["不会"], "expect_refusal": False, "holdout": False},

    {"id": "F05", "type": "easy", "question": "收到高版本CMDB新证据后，已解决的核验单会自动变成什么状态？",
     "expected_sources": ["cmdb_webhook_spec.txt"], "expect_answerable": True,
     "must_include": ["pending_recheck"], "expect_refusal": False, "holdout": False},

    {"id": "F06", "type": "easy", "question": "切流操作执行后需要观察目标可用区延迟与错误率几分钟？",
     "expected_sources": ["traffic_shift_sop.txt"], "expect_answerable": True,
     "must_include": ["5"], "expect_refusal": False, "holdout": False},

    {"id": "F07", "type": "easy", "question": "当CPU利用率持续超过百分之多少时建议执行弹性扩容？",
     "expected_sources": ["scale_out_sop.txt"], "expect_answerable": True,
     "must_include": ["75%"], "expect_refusal": False, "holdout": False},

    {"id": "F08", "type": "easy", "question": "华北可用区B（AZ2）允许执行变更的时段是几点到几点？",
     "expected_sources": ["cluster_az_spec.txt"], "expect_answerable": True,
     "must_include": ["11:00", "21:00"], "expect_refusal": False, "holdout": False},

    # ==================== 新增负例：3 条 ====================
    {"id": "N11", "type": "negative", "question": "JIT临时提权凭证可以借给同组的另一名同事共用吗？",
     "expected_sources": ["jit_access_policy.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不能确认"],
     "expect_refusal": True, "holdout": False},

    {"id": "N12", "type": "negative", "question": "灰度发布期间可以手动指定只把北京联通用户切过去吗？",
     "expected_sources": ["release_policy.txt"], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不能确认"],
     "expect_refusal": True, "holdout": False},

    {"id": "N13", "type": "negative", "question": "支持直接通过短信回复验证码完成生产回滚审批吗？",
     "expected_sources": [], "expect_answerable": False,
     "must_include": ["无法", "没有", "未提及", "不能确认"],
     "expect_refusal": True, "holdout": False},
]


def all_cases():
    return list(DATASET)


def retrieval_cases(include_holdout: bool = True):
    return [
        c for c in DATASET
        if c["expected_sources"] and (include_holdout or not c["holdout"])
    ]


def answerability_cases(include_holdout: bool = True):
    return [c for c in DATASET if include_holdout or not c["holdout"]]


def agent_cases(include_holdout: bool = True, include_multiturn: bool = False):
    return [
        c for c in DATASET
        if (include_holdout or not c["holdout"])
        and (include_multiturn or not c.get("history"))
    ]


def multiturn_cases(include_holdout: bool = True):
    return [
        c for c in DATASET
        if c.get("history") and (include_holdout or not c["holdout"])
    ]


def stats():
    from collections import Counter
    c = Counter(x["type"] for x in DATASET)
    h = sum(1 for x in DATASET if x["holdout"])
    return dict(total=len(DATASET), by_type=dict(c), holdout=h)


if __name__ == "__main__":
    s = stats()
    print(f"题目总数: {s['total']}")
    for k, v in s["by_type"].items():
        print(f"  {k:<12} {v} 条")
    print(f"留出集(holdout): {s['holdout']} 条")
    print(f"参与检索评测: {len(retrieval_cases())} 条")
