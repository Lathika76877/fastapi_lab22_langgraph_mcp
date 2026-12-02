import time
from typing import Any, Dict, List, Optional
from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from sqlalchemy.orm import Session

from . import genai_service, models, rag_service


def _build_user_tools(db: Session, current_user: models.User):
    @tool
    def search_knowledge_base(query: str, source_filename: Optional[str] = None) -> str:
        """Search ingested company documents and policies in pgvector using semantic similarity.
        Use this tool whenever the user asks about engineering policies, architecture docs, or uploaded files."""
        matches = rag_service.search_similar_chunks(
            db=db, query=query, top_k=3, source_filename=source_filename
        )
        if not matches:
            return "No relevant documents found in the knowledge base."
        formatted = []
        for m in matches:
            src = m["source_filename"] if isinstance(m, dict) else m.source_filename
            idx = m["chunk_index"] if isinstance(m, dict) else m.chunk_index
            sim = m["similarity_score"] if isinstance(m, dict) else m.similarity_score
            cnt = m["content"] if isinstance(m, dict) else m.content
            formatted.append(f"[{src} | Chunk #{idx} | Sim: {sim}]: {cnt}")
        return "\n\n".join(formatted)

    @tool
    def lookup_team_directory(role_filter: Optional[str] = None) -> str:
        """List registered team members from PostgreSQL, optionally filtered by role (e.g. 'developer', 'ai_engineer', 'admin')."""
        q = db.query(models.User).filter(models.User.is_active.is_(True))
        if role_filter:
            q = q.filter(models.User.role.ilike(f"%{role_filter}%"))
        users = q.limit(20).all()
        if not users:
            return f"No active users found matching role='{role_filter}'."
        return "\n".join(
            f"- ID {u.id}: {u.full_name} ({u.email}) | Role: {u.role}" for u in users
        )

    @tool
    def get_platform_telemetry() -> str:
        """Retrieve current user's GenAI token consumption and total authenticated API audit log counts."""
        api_calls = (
            db.query(models.RequestLog)
            .filter(models.RequestLog.user_id == current_user.id)
            .count()
        )
        token_rows = (
            db.query(models.GenAITokenLog)
            .filter(models.GenAITokenLog.user_id == current_user.id)
            .all()
        )
        total_toks = sum(r.total_tokens for r in token_rows)
        return (
            f"User {current_user.full_name} (ID {current_user.id}) has {api_calls} logged API requests "
            f"and {total_toks} cumulative GenAI tokens across {len(token_rows)} LLM calls."
        )

    return [search_knowledge_base, lookup_team_directory, get_platform_telemetry]


def run_tool_calling_agent(
    db: Session,
    current_user: models.User,
    task: str,
    max_iterations: int = 4,
) -> Dict[str, Any]:
    start_time = time.perf_counter()
    tools = _build_user_tools(db, current_user)
    tool_map = {t.name: t for t in tools}

    llm = genai_service._build_chat_model(temperature=0.0, max_tokens=1024)
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are an autonomous AI Engineering assistant with access to enterprise tools. "
                "Call the provided tools whenever factual lookup is needed, then synthesize a clear, accurate final answer."
            )
        ),
        HumanMessage(content=task),
    ]

    traces: List[Dict[str, Any]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    iterations = 0
    final_text = ""

    for step in range(1, max_iterations + 1):
        iterations = step
        try:
            ai_msg = llm_with_tools.invoke(messages)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Agent LLM invocation failed: {exc}")

        usage = getattr(ai_msg, "usage_metadata", None) or {}
        total_prompt_tokens += int(usage.get("input_tokens", 0))
        total_completion_tokens += int(usage.get("output_tokens", 0))
        messages.append(ai_msg)

        if not getattr(ai_msg, "tool_calls", None):
            final_text = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            break

        for tc in ai_msg.tool_calls:
            tool_name = tc["name"]
            tool_args = tc.get("args", {})
            tool_fn = tool_map.get(tool_name)
            if tool_fn is None:
                observation = f"Error: Unknown tool '{tool_name}'."
            else:
                observation = str(tool_fn.invoke(tool_args))

            traces.append(
                {
                    "tool_name": tool_name,
                    "arguments": tool_args,
                    "output_preview": observation[:250] + ("..." if len(observation) > 250 else ""),
                }
            )
            messages.append(ToolMessage(content=observation, tool_call_id=tc["id"]))
    else:
        final_text = "Reached maximum reasoning iterations before finalizing response. Please refine your request."

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    total_tokens = total_prompt_tokens + total_completion_tokens

    token_log = models.GenAITokenLog(
        user_id=current_user.id,
        endpoint="/genai/agent",
        model_name=genai_service.LLM_MODEL_NAME,
        extraction_type="tool_calling_agent",
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        total_tokens=total_tokens,
        latency_ms=elapsed_ms,
    )
    db.add(token_log)
    db.commit()

    return {
        "task": task,
        "final_answer": final_text.strip(),
        "tool_calls_executed": traces,
        "iterations_used": iterations,
        "telemetry": {
            "model_used": genai_service.LLM_MODEL_NAME,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": elapsed_ms,
        },
    }
