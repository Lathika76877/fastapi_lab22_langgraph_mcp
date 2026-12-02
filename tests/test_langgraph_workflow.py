from app.langgraph_agent import build_assistant_graph, route_after_understand


def test_route_after_understand_branches():
    assert route_after_understand({"intent_category": "knowledge_rag"}) == "rag_retrieval"
    assert route_after_understand({"intent_category": "tool_action"}) == "agent_reason"
    assert route_after_understand({"intent_category": "general_chat"}) == "agent_reason"


def test_compiled_langgraph_mermaid_topology():
    graph = build_assistant_graph(db=None)
    mermaid = graph.get_graph().draw_mermaid()
    for node_name in ["understand", "rag_retrieval", "agent_reason", "tools", "final_respond"]:
        assert node_name in mermaid
