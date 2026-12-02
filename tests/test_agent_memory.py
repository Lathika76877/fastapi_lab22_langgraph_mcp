from app import agent_memory


def test_user_scoped_memory_isolation_and_sliding_window():
    # Ensure clean slate for user 1 and user 2 on the same session_id
    agent_memory.clear_short_term_memory(user_id=1, session_id="pytest-demo")
    agent_memory.clear_short_term_memory(user_id=2, session_id="pytest-demo")

    # Append 3 exchanges (6 messages) with max_store_items=4 to verify LTRIM sliding window
    for i in range(1, 4):
        agent_memory.append_short_term_memory(
            user_id=1,
            session_id="pytest-demo",
            human_text=f"Question {i}",
            ai_text=f"Answer {i}",
            max_store_items=4,
        )

    user1_state = agent_memory.inspect_short_term_memory(user_id=1, session_id="pytest-demo")
    assert user1_state["message_count"] == 4
    assert 0 < user1_state["ttl_seconds"] <= 1800
    assert user1_state["messages"][0]["content"] == "Question 2"
    assert user1_state["messages"][-1]["content"] == "Answer 3"

    # User 2 must see 0 messages on the same session_id
    user2_state = agent_memory.inspect_short_term_memory(user_id=2, session_id="pytest-demo")
    assert user2_state["message_count"] == 0

    # Cleanup
    assert agent_memory.clear_short_term_memory(user_id=1, session_id="pytest-demo") is True
    assert agent_memory.inspect_short_term_memory(user_id=1, session_id="pytest-demo")["message_count"] == 0
