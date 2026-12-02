from types import SimpleNamespace
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import models
from app.langgraph_agent import _persist_agent_decisions
from app.main import get_agent_observability_summary, list_agent_decision_traces


def test_agent_decision_persistence_and_analytics():
    engine = create_engine("sqlite:///:memory:")
    models.AgentDecisionLog.__table__.create(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()

    # 1. Direct-response run (step_order = 0)
    _persist_agent_decisions(
        db=db,
        run_id="run_direct_001",
        user_id=1,
        session_id="obs-session-1",
        intent_category="general_chat",
        invoked_tools=[],
        execution_path=["understand", "agent_reason", "final_respond"],
        latency_ms=120.0,
    )

    # 2. Multi-tool run (step_order = 1 and 2 sharing run_id)
    _persist_agent_decisions(
        db=db,
        run_id="run_multi_002",
        user_id=1,
        session_id="obs-session-1",
        intent_category="tool_action",
        invoked_tools=[
            {"tool_name": "postgres_user_lookup", "arguments": {"role": "ai_engineer"}, "output": "2 users"},
            {"tool_name": "finance_calculator", "arguments": {"operation": "arithmetic", "expression": "2 * 1500"}, "output": "3000.0"},
        ],
        execution_path=["understand", "agent_reason", "tools", "agent_reason", "final_respond"],
        latency_ms=480.0,
    )

    user1 = SimpleNamespace(id=1, role="ai_engineer")
    calc_traces = list_agent_decision_traces(session_id="obs-session-1", tool_name="finance_calculator", skip=0, limit=50, db=db, current_user=user1)
    assert len(calc_traces) == 1
    assert calc_traces[0].run_id == "run_multi_002"
    assert calc_traces[0].step_order == 2

    summary = get_agent_observability_summary(db=db, current_user=user1)
    assert summary["total_agent_runs"] == 2
    assert summary["total_tool_invocations"] == 2
    assert summary["avg_run_latency_ms"] == 300.0
    assert summary["tool_breakdown"] == {"postgres_user_lookup": 1, "finance_calculator": 1}
