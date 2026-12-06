from src.router.intent_router import IntentType, ThreeWayIntentRouter


def test_single_intents_and_entity_extraction():
    router = ThreeWayIntentRouter()

    res_qa = router.route("2026年国家奖学金评选条件是什么？")
    assert res_qa.primary_intent == IntentType.POLICY_QA
    assert res_qa.extracted_entities["years"] == "2026"
    assert res_qa.extracted_entities["domain_topic"] == "奖学金"

    res_cmp = router.route("对比一下专硕和学硕在毕业要求上的区别")
    assert res_cmp.primary_intent == IntentType.MULTI_DOC_COMPARE

    res_ticket = router.route("帮我提交一张宿舍空调报修申请")
    assert res_ticket.primary_intent == IntentType.SERVICE_TICKET
    assert res_ticket.route_target == "ticket_action_agent"

    res_urgent = router.route("食堂重复扣费了，请立刻核查退款投诉！")
    assert res_urgent.primary_intent == IntentType.COMPLAINT_URGENT

    res_handoff = router.route("请直接帮我转人工客服处理")
    assert res_handoff.primary_intent == IntentType.HUMAN_HANDOFF


def test_compound_intent_detection():
    """验证复合问题能同时识别主意图与并行辅意图。"""
    router = ThreeWayIntentRouter()
    res = router.route("请帮我对比一等和二等奖学金的区别，顺便帮我提交奖学金申请")
    assert res.is_compound is True
    assert {res.primary_intent, *res.secondary_intents} >= {
        IntentType.MULTI_DOC_COMPARE,
        IntentType.SERVICE_TICKET,
    }