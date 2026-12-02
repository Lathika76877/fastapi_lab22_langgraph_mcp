import ast
import operator
import time
from typing import Any, Dict, List, Literal, Optional
from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from sqlalchemy.orm import Session

from . import genai_service, models, rag_service

# Safe AST operators for deterministic arithmetic without raw eval()
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval_arithmetic(expr: str) -> float:
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported arithmetic expression: {expr}")

    tree = ast.parse(expr.strip(), mode="eval")
    return round(_eval(tree.body), 4)


def build_agentic_toolset(db: Session):
    @tool
    def general_knowledge_search(query: str) -> str:
        """Search uploaded company documents, technical specs, and policies in pgvector.
        Use this tool when the user asks about policies, architecture, or stored knowledge."""
        matches = rag_service.search_similar_chunks(db=db, query=query, top_k=3)
        if not matches:
            return "No matching documents found in the knowledge base."
        formatted = []
        for m in matches:
            src = m["source_filename"] if isinstance(m, dict) else m.source_filename
            idx = m["chunk_index"] if isinstance(m, dict) else m.chunk_index
            sim = m["similarity_score"] if isinstance(m, dict) else m.similarity_score
            cnt = m["content"] if isinstance(m, dict) else m.content
            formatted.append(f"[{src} | Chunk #{idx} | Score: {sim}]: {cnt}")
        return "\n\n".join(formatted)

    @tool
    def finance_calculator(
        operation: Literal["arithmetic", "roi", "cagr", "budget_split"],
        expression: Optional[str] = None,
        initial_value: Optional[float] = None,
        final_value: Optional[float] = None,
        periods: Optional[int] = None,
    ) -> str:
        """Perform exact arithmetic or financial calculations (ROI percentage, CAGR, or equal budget split).
        - For 'arithmetic': provide a math expression like '(1250 * 4) + 500'.
        - For 'roi': provide initial_value and final_value.
        - For 'cagr': provide initial_value, final_value, and periods (years).
        - For 'budget_split': provide initial_value (total budget) and periods (number of recipients)."""
        try:
            if operation == "arithmetic":
                if not expression:
                    return "Error: 'expression' is required for arithmetic operation."
                val = _safe_eval_arithmetic(expression)
                return f"Arithmetic result for '{expression}' = {val}"

            if operation == "roi":
                if initial_value is None or final_value is None or initial_value == 0:
                    return "Error: non-zero 'initial_value' and 'final_value' are required for ROI."
                roi_pct = round(((final_value - initial_value) / initial_value) * 100, 2)
                net_gain = round(final_value - initial_value, 2)
                return f"ROI = {roi_pct}% (Net gain: {net_gain})"

            if operation == "cagr":
                if not initial_value or not final_value or not periods or periods <= 0:
                    return "Error: positive 'initial_value', 'final_value', and 'periods' are required for CAGR."
                cagr_pct = round((((final_value / initial_value) ** (1 / periods)) - 1) * 100, 2)
                return f"CAGR over {periods} periods = {cagr_pct}%"

            if operation == "budget_split":
                if initial_value is None or not periods or periods <= 0:
                    return "Error: 'initial_value' (total budget) and positive 'periods' (count) are required."
                per_unit = round(initial_value / periods, 2)
                return f"Budget split of {initial_value} across {periods} units = {per_unit} per unit"

            return f"Unsupported operation: {operation}"
        except Exception as exc:
            return f"Calculation error: {exc}"

    @tool
    def postgres_user_lookup(
        email: Optional[str] = None,
        role: Optional[str] = None,
        active_only: bool = True,
    ) -> str:
        """Query the PostgreSQL users table to find registered users by email or role (e.g., 'member', 'developer', 'ai_engineer', 'admin')."""
        q = db.query(models.User)
        if active_only:
            q = q.filter(models.User.is_active.is_(True))
        if email:
            q = q.filter(models.User.email.ilike(f"%{email}%"))
        if role:
            q = q.filter(models.User.role.ilike(f"%{role}%"))
        users = q.limit(25).all()
        if not users:
            return "No matching users found in PostgreSQL."
        return "\n".join(
            f"ID={u.id} | Name={u.full_name} | Email={u.email} | Role={u.role} | Active={u.is_active}"
            for u in users
        )

    return [general_knowledge_search, finance_calculator, postgres_user_lookup]


def execute_multi_tool_query(db: Session, query: str) -> Dict[str, Any]:
    start_time = time.perf_counter()
    tools = build_agentic_toolset(db)
    tool_registry = {t.name: t for t in tools}

    llm = genai_service._build_chat_model(temperature=0.0, max_tokens=1024)
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are an intelligent enterprise agent with three specialized tools: "
                "general_knowledge_search, finance_calculator, and postgres_user_lookup. "
                "Dynamically select and invoke the appropriate tool(s) before answering."
            )
        ),
        HumanMessage(content=query),
    ]

    invoked_records: List[Dict[str, Any]] = []

    for _ in range(5):
        try:
            ai_msg = llm_with_tools.invoke(messages)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Upstream LLM agent call failed: {exc}")

        messages.append(ai_msg)

        if not getattr(ai_msg, "tool_calls", None):
            final_answer = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "query": query,
                "final_answer": final_answer.strip(),
                "selected_tools": invoked_records,
                "latency_ms": elapsed_ms,
            }

        for tc in ai_msg.tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            fn = tool_registry.get(name)
            output = str(fn.invoke(args)) if fn else f"Unknown tool: {name}"
            invoked_records.append({"tool_name": name, "arguments": args, "output": output})
            messages.append(ToolMessage(content=output, tool_call_id=tc["id"]))

    raise HTTPException(status_code=500, detail="Agent exceeded maximum tool selection steps.")
