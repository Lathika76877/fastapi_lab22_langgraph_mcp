from mcp_server.server import audit_policy_compliance, finance_calculator


def test_mcp_finance_calculator_arithmetic_and_roi():
    arith = finance_calculator(operation="arithmetic", expression="(1500 * 4) + 250")
    assert "6250.0" in arith

    roi = finance_calculator(operation="roi", initial_value=10000, final_value=14500)
    assert "45.0%" in roi

    cagr = finance_calculator(operation="cagr", initial_value=10000, final_value=14641, periods=4)
    assert "10.0%" in cagr


def test_mcp_audit_policy_prompt_template():
    prompt_text = audit_policy_compliance(topic="JWT token expiration")
    assert "search_knowledge_base" in prompt_text
    assert "postgres_user_lookup" in prompt_text
    assert "JWT token expiration" in prompt_text
