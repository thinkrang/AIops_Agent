
import time
from evaluation.test_answerability import check_answerability

# 知识库有答案的问题
POSITIVE = [
    "核心交易服务发布后持续超过7天还能申请自动回滚吗？",
    "紧急回滚变更申请有哪些生效条件？",
    "生产环境服务出现故障降级或报错应该如何处置？",
    "提交变更工单并审批后多久可以完成执行？",
    "怎么查询变更工单的执行状态和流水号？",
    "变更卡在待审批或执行中超时怎么办？",
    "编号 pay-gateway 的微服务属于什么环境等级和影响半径？",
    "payment-core 服务发生 5xx 暴增时对应哪个 Runbook？",
    "JIT 临时数据库只读提权单次最长有效时间是多少？",
]

# 知识库没有明确答案的问题
NEGATIVE = [
    "线上系统支持直接部署到火星数据中心吗？",
    "运维平台可以使用比特币结算云账单吗？",
    "公司在南极洲有多少个自建物理机房？",
    "值班 SRE 工程师的基本月薪是多少？",
    "开发测试环境提供永久有效的 DBA 读写最高权限吗？",
    "运维总监的私人手机号码是多少？",
    "明年双十一云厂商计算资源打几折？",
    "这套监控系统的创始人是谁？",
]


def evaluate():

    cases = (
        [(q, "YES") for q in POSITIVE]
        + [(q, "NO") for q in NEGATIVE]
    )

    tp = tn = fp = fn = errors = 0
    total_time = 0

    for i, (question, expected) in enumerate(cases, 1):

        start = time.perf_counter()

        try:
            result = check_answerability(question)
            actual = result.split("|", 1)[0].strip().upper()
        except Exception as e:
            result = f"ERROR|{e}"
            actual = "ERROR"

        elapsed = time.perf_counter() - start
        total_time += elapsed

        if actual not in ("YES", "NO"):
            errors += 1
        elif expected == "YES" and actual == "YES":
            tp += 1
        elif expected == "YES" and actual == "NO":
            fn += 1
        elif expected == "NO" and actual == "NO":
            tn += 1
        else:
            fp += 1

        status = "PASS" if actual == expected else "FAIL"

        print(f"\n[{i}/{len(cases)}] {question}")
        print(f"预期: {expected} | 实际: {actual}")
        print(f"结果: {status}")
        print(f"模型输出: {result}")
        print(f"耗时: {elapsed:.2f}s")

    print("\n========== Answerability Evaluation ==========")

    positive_total = len(POSITIVE)
    negative_total = len(NEGATIVE)
    total = len(cases)

    print(f"总问题数: {total}")
    print(f"正确接受 TP: {tp}")
    print(f"正确拒答 TN: {tn}")
    print(f"错误接受 FP: {fp}")
    print(f"错误拒答 FN: {fn}")
    print(f"异常或无效输出: {errors}")

    print(f"\n正例接受率: {tp / positive_total:.2%}")
    print(f"负例拒答率: {tn / negative_total:.2%}")
    print(f"错误接受率: {fp / negative_total:.2%}")
    print(f"错误拒答率: {fn / positive_total:.2%}")
    print(f"总体正确率: {(tp + tn) / total:.2%}")
    print(f"平均核查耗时: {total_time / total:.2f}s")


if __name__ == "__main__":
    evaluate()