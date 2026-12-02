import operator
import time
import uuid
from typing import Annotated, Any, Dict, List, Literal, TypedDict
from fastapi import HTTPException
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import agent_memory, agentic_tools, genai_service, models, rag_service


class IntentClassification(BaseModel):
    intent: Literal["knowledge_rag", "tool_action", "general_chat"] = Field(
        ...,
        description=(
            "'knowledge_rag' if the query asks about uploaded documents/policies; "
            "'tool_action' if it requires math/finance calculations or PostgreSQL user lookups; "
            "'general_chat' for general conversation."
        ),
    )


class AgentGraphState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    user_query: str
    intent_category: str
    retrieved_context: str
    execution_path: Annotated[List[str], operator.add]


def route_after_understand(state: AgentGraphState) -> Literal["rag_retrieval", "agent_reason"]:
    if state.get("intent_category") == "knowledge_rag":
        return "rag_retrieval"
    return "agent_reason"


def _persist_agent_decisions(
    db: Session,
    run_id: str,
    user_id: int,
    session_id: str,
    intent_category: str,
    invoked_tools: List[Dict[str, Any]],
    execution_path: List[str],
    latency_ms: float,
) -> None:
    if not invoked_tools:
        db.add(
            models.AgentDecisionLog(
                run_id=run_id,
                user_id=user_id,
                session_id=session_id,
                step_order=0,
                intent_category=intent_category,
                tool_name="direct_response_no_tool",
                tool_input_json={},
                tool_output="Answered directly without external tool invocation.",
                execution_path=execution_path,
                latency_ms=latency_ms,
            )
        )
    else:
        for idx, item in enumerate(invoked_tools, start=1):
            db.add(
                models.AgentDecisionLog(
                    run_id=run_id,
                    user_id=user_id,
                    session_id=session_id,
                    step_order=idx,
                    intent_category=intent_category,
                    tool_name=item["tool_name"],
                    tool_input_json=item["arguments"],
                    tool_output=item["output"],
                    execution_path=execution_path,
                    latency_ms=latency_ms,
                )
            )
    db.commit()


def build_assistant_graph(db: Session):
    tools = agentic_tools.build_agentic_toolset(db)
    tool_node = ToolNode(tools)

    # Node 1: Understand Intent
    def understand_intent_node(state: AgentGraphState) -> Dict[str, Any]:
        classifier_llm = genai_service._build_chat_model(temperature=0.0, max_tokens=64).with_structured_output(
            IntentClassification
        )
        classification = classifier_llm.invoke(
            [
                SystemMessage(content="Classify the user's primary intent accurately."),
                HumanMessage(content=state["user_query"]),
            ]
        )
        return {
            "intent_category": classification.intent,
            "execution_path": ["understand"],
        }

    # Node 2A: RAG Retrieval Node
    def rag_retrieval_node(state: AgentGraphState) -> Dict[str, Any]:
        matches = rag_service.search_similar_chunks(db=db, query=state["user_query"], top_k=3)
        if not matches:
            ctx = "No relevant policy chunks retrieved from pgvector."
        else:
            formatted = []
            for m in matches:
                src = m["source_filename"] if isinstance(m, dict) else m.source_filename
                idx = m["chunk_index"] if isinstance(m, dict) else m.chunk_index
                cnt = m["content"] if isinstance(m, dict) else m.content
                formatted.append(f"[{src} | Chunk #{idx}]: {cnt}")
            ctx = "\n\n".join(formatted)
        return {
            "retrieved_context": ctx,
            "execution_path": ["rag_retrieval"],
        }

    # Node 2B: Reasoning & Tool Decision Node
    def agent_reason_node(state: AgentGraphState) -> Dict[str, Any]:
        llm = genai_service._build_chat_model(temperature=0.0, max_tokens=1024).bind_tools(tools)
        sys_text = (
            "You are an enterprise LangGraph assistant. Use retrieved context if present and invoke tools "
            "whenever additional database or financial calculations are needed."
        )
        if state.get("retrieved_context"):
            sys_text += f"\n\nRetrieved Knowledge Base Context:\n{state['retrieved_context']}"

        prompt_msgs = [SystemMessage(content=sys_text)] + state["messages"]
        ai_response = llm.invoke(prompt_msgs)
        return {
            "messages": [ai_response],
            "execution_path": ["agent_reason"],
        }

    # Node 3: Final Response Formatter Node
    def final_respond_node(state: AgentGraphState) -> Dict[str, Any]:
        return {"execution_path": ["final_respond"]}

    # Assemble & Compile StateGraph
    builder = StateGraph(AgentGraphState)
    builder.add_node("understand", understand_intent_node)
    builder.add_node("rag_retrieval", rag_retrieval_node)
    builder.add_node("agent_reason", agent_reason_node)
    builder.add_node("tools", tool_node)
    builder.add_node("final_respond", final_respond_node)

    builder.add_edge(START, "understand")
    builder.add_conditional_edges(
        "understand",
        route_after_understand,
        {"rag_retrieval": "rag_retrieval", "agent_reason": "agent_reason"},
    )
    builder.add_edge("rag_retrieval", "agent_reason")
    builder.add_conditional_edges(
        "agent_reason",
        tools_condition,
        {"tools": "tools", "__end__": "final_respond"},
    )
    builder.add_edge("tools", "agent_reason")
    builder.add_edge("final_respond", END)

    return builder.compile()


def run_langgraph_assistant(
    db: Session,
    user_id: int,
    session_id: str,
    query: str,
) -> Dict[str, Any]:
    start_time = time.perf_counter()

    # Load prior Redis short-term turns
    stored_turns = agent_memory.load_short_term_memory(user_id, session_id, limit=8)
    initial_messages: List[AnyMessage] = [
        HumanMessage(content=t["content"]) if t["role"] == "human" else AIMessage(content=t["content"])
        for t in stored_turns
    ]
    initial_messages.append(HumanMessage(content=query))

    graph = build_assistant_graph(db)
    try:
        final_state = graph.invoke(
            {
                "messages": initial_messages,
                "user_query": query,
                "intent_category": "general_chat",
                "retrieved_context": "",
                "execution_path": [],
            },
            config={"recursion_limit": 12},
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LangGraph execution failed: {exc}")

    # Extract tool call records from final message list
    invoked_tools: List[Dict[str, Any]] = []
    tool_outputs_by_id: Dict[str, str] = {}
    for msg in final_state["messages"]:
        if isinstance(msg, ToolMessage):
            tool_outputs_by_id[msg.tool_call_id] = str(msg.content)

    for msg in final_state["messages"][len(initial_messages) - 1 :]:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                invoked_tools.append(
                    {
                        "tool_name": tc["name"],
                        "arguments": tc.get("args", {}),
                        "output": tool_outputs_by_id.get(tc["id"], ""),
                    }
                )

    last_msg = final_state["messages"][-1]
    final_answer = (last_msg.content if hasattr(last_msg, "content") else str(last_msg)).strip()

    agent_memory.append_short_term_memory(user_id, session_id, query, final_answer)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    run_id = uuid.uuid4().hex
    _persist_agent_decisions(
        db=db,
        run_id=run_id,
        user_id=user_id,
        session_id=session_id,
        intent_category=final_state.get("intent_category", "general_chat"),
        invoked_tools=invoked_tools,
        execution_path=final_state.get("execution_path", []),
        latency_ms=elapsed_ms,
    )

    return {
        "session_id": session_id,
        "query": query,
        "intent_category": final_state.get("intent_category", "general_chat"),
        "execution_path": final_state.get("execution_path", []),
        "final_answer": final_answer,
        "selected_tools": invoked_tools,
        "latency_ms": elapsed_ms,
    }
