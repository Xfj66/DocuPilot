from src.router.intent_router import IntentType, ThreeWayIntentRouter

LABELED_DATASET: list[tuple[str, IntentType]] = [
    # 1. policy_qa (12条)
    ("国家奖学金申请的绩点排名要求是多少？", IntentType.POLICY_QA),
    ("科研项目差旅费报销需要提供哪些票据？", IntentType.POLICY_QA),
    ("研究生毕业答辩前发表论文的具体规定是什么？", IntentType.POLICY_QA),
    ("图书馆寒暑假期间的开放时间和借阅期限怎么算？", IntentType.POLICY_QA),
    ("新生入学户口迁移办理流程是什么？", IntentType.POLICY_QA),
    ("校内勤工助学岗位的薪酬标准是多少？", IntentType.POLICY_QA),
    ("硕士生申请出国联合培养需要满足什么条件？", IntentType.POLICY_QA),
    ("实验室危化品采购审批在哪里办理？", IntentType.POLICY_QA),
    ("学生医保异地就医备案如何操作？", IntentType.POLICY_QA),
    ("校园网账号毕业后还能保留多久？", IntentType.POLICY_QA),
    ("缓考申请必须在考试前几天提交？", IntentType.POLICY_QA),
    ("硕士开题报告未通过二次答辩的间隔时间规定", IntentType.POLICY_QA),
    # 2. multi_doc_compare (10条)
    ("对比一下一等学业奖学金和二等学业奖学金的评选差异", IntentType.MULTI_DOC_COMPARE),
    ("2025版和2026版硕士培养方案在必修学分上有什么区别？", IntentType.MULTI_DOC_COMPARE),
    ("专硕和学硕在毕业要求与实习学分上的不同点有哪些？", IntentType.MULTI_DOC_COMPARE),
    ("校内公费医疗和大学生商业保险的报销比例对比", IntentType.MULTI_DOC_COMPARE),
    ("国家励志奖学金和国家助学金哪个资助额度更高，各自要求是什么？", IntentType.MULTI_DOC_COMPARE),
    ("比较一下主楼研讨室和图书馆研修间的预约规则差异", IntentType.MULTI_DOC_COMPARE),
    ("硕博连读和普通申请考核制博士在年限上的区别", IntentType.MULTI_DOC_COMPARE),
    ("不同学院的科研成果认定标准相比有什么不同？", IntentType.MULTI_DOC_COMPARE),
    ("对比校园卡实体卡和虚拟电子卡的消费限额规则", IntentType.MULTI_DOC_COMPARE),
    ("普通快递报销和冷链样品运输报销的材料区别", IntentType.MULTI_DOC_COMPARE),
    # 3. service_ticket (12条)
    ("帮我提交一张东区3栋宿舍空调漏水的维修工单", IntentType.SERVICE_TICKET),
    ("我要申请开具一份中英文成绩单用于实习投递", IntentType.SERVICE_TICKET),
    ("请帮我办理下周一去北京参加学术会议的请假登记", IntentType.SERVICE_TICKET),
    ("帮我预约明天上午9点信息楼402会议室", IntentType.SERVICE_TICKET),
    ("我的学生证丢了，帮我提交补办申请", IntentType.SERVICE_TICKET),
    ("请帮我重置一下统一身份认证门户的登录密码", IntentType.SERVICE_TICKET),
    ("我要办理实验室门禁权限开通申请", IntentType.SERVICE_TICKET),
    ("帮我登记一下下周校外专家进校的车辆预约", IntentType.SERVICE_TICKET),
    ("请帮我提交一份体育馆羽毛球场地退费申请", IntentType.SERVICE_TICKET),
    ("我要开具一张在读证明原件，帮我走一下流程", IntentType.SERVICE_TICKET),
    ("帮我修改一下财务系统绑定的银行卡号", IntentType.SERVICE_TICKET),
    ("提交一份网络端口故障排查工单，研楼501断网了", IntentType.SERVICE_TICKET),
    # 4. complaint_urgent (10条)
    ("一食堂二楼窗口刚才多扣了我两份饭钱，请立刻核查退款！", IntentType.COMPLAINT_URGENT),
    ("选课系统今天一直报错502完全进不去，急需修复", IntentType.COMPLAINT_URGENT),
    ("上周提交的宿舍网络报修至今没人处理，我要投诉效率太慢了", IntentType.COMPLAINT_URGENT),
    ("财务报销系统崩溃导致单据丢失，请加急处理", IntentType.COMPLAINT_URGENT),
    ("图书馆自习室占座现象严重且管理员态度差，我要反馈投诉", IntentType.COMPLAINT_URGENT),
    ("校园网突然断网导致集群训练中断，请马上排查故障", IntentType.COMPLAINT_URGENT),
    ("教务系统无法登录，明天就要截止选课了，非常紧急！", IntentType.COMPLAINT_URGENT),
    ("班车无故晚点半小时也没通知，严重不满", IntentType.COMPLAINT_URGENT),
    ("实验室空调故障漏水把设备淋湿了，请加急派人维修", IntentType.COMPLAINT_URGENT),
    ("校医院收费窗口重复扣费，请尽快退回", IntentType.COMPLAINT_URGENT),
    # 5. human_handoff (6条)
    ("机器人回答解决不了我的问题，请直接转人工客服", IntentType.HUMAN_HANDOFF),
    ("我的学籍异动情况比较特殊，需要找真人客服沟通", IntentType.HUMAN_HANDOFF),
    ("转人工处理，我要和教务处值班老师直接对话", IntentType.HUMAN_HANDOFF),
    ("不要自动回复了，帮我安排人工服务专员联系我", IntentType.HUMAN_HANDOFF),
    ("请转接人工客服核对我的国际会议资助资格", IntentType.HUMAN_HANDOFF),
    ("找客服人工介入处理这笔异常订单", IntentType.HUMAN_HANDOFF),
]


def evaluate_router() -> None:
    router = ThreeWayIntentRouter()
    total = len(LABELED_DATASET)

    pattern_hits = 0
    semantic_hits = 0
    fused_hits = 0

    for query, expected in LABELED_DATASET:
        p_scores = router.score_by_pattern(query)
        s_scores = router.score_by_semantic(query)
        decision = router.route(query)

        if max(p_scores.items(), key=lambda x: x[1])[0] == expected:
            pattern_hits += 1
        if max(s_scores.items(), key=lambda x: x[1])[0] == expected:
            semantic_hits += 1
        if decision.primary_intent == expected:
            fused_hits += 1

    p_acc = pattern_hits / total * 100
    s_acc = semantic_hits / total * 100
    f_acc = fused_hits / total * 100
    best_single = max(p_acc, s_acc)

    print(f"\n=== DocuPilot 意图识别离线评测（样本总数: {total}） ===")
    print(f"- 单一规则匹配准确率   : {p_acc:.1f}% ({pattern_hits}/{total})")
    print(f"- 单一语义原型准确率   : {s_acc:.1f}% ({semantic_hits}/{total})")
    print(f"- 三路加权融合准确率   : {f_acc:.1f}% ({fused_hits}/{total}) | 较最优单路提升 +{f_acc - best_single:.1f}%")


if __name__ == "__main__":
    evaluate_router()