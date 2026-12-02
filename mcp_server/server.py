import os
import ast
import operator
import os
import sys
from typing import Literal, Optional

# Ensure project root is on sys.path when launched via `mcp dev mcp_server/server.py`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mcp.server.fastmcp import FastMCP
from app.database import SessionLocal
from app import models

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast_node(node.operand))
    raise ValueError("Unsupported arithmetic expression")


def _safe_eval_arithmetic(expression: str) -> float:
    tree = ast.parse(expression.strip(), mode="eval")
    return round(float(_eval_ast_node(tree.body)), 6)


# Initialize the MCP Server
mcp = FastMCP(
    name="AI Engineering Track Enterprise MCP Server",
    instructions=(
        "Enterprise MCP server exposing PostgreSQL user directory lookup, deterministic financial/math "
        "calculations, and pgvector RAG semantic document search."
    ),
    port=int(os.getenv("MCP_PORT", "8001")),
)


# ---------------------------------------------------------------------------
# 1. MCP TOOLS (Model-Controlled Executable Functions)
# ---------------------------------------------------------------------------

@mcp.tool()
def search_knowledge_base(
    query: str,
    top_k: int = 3,
    source_filename: Optional[str] = None,
) -> str:
    """Search ingested company policies and technical documents in pgvector using semantic similarity.

    Args:
        query: Natural language search question or topic.
        top_k: Number of top matching document chunks to retrieve (1-10).
        source_filename: Optional exact filename filter (e.g., 'engineering_policy.md').
    """
    db = SessionLocal()
    try:
        try:
            from app import rag_service
            matches = rag_service.search_similar_chunks(
                db=db,
                query=query,
                top_k=min(max(top_k, 1), 10),
                source_filename=source_filename,
            )
            if not matches:
                return "No matching documents found in the pgvector knowledge base."
            formatted = []
            for m in matches:
                src = m["source_filename"] if isinstance(m, dict) else m.source_filename
                idx = m["chunk_index"] if isinstance(m, dict) else m.chunk_index
                sim = m["similarity_score"] if isinstance(m, dict) else m.similarity_score
                cnt = m["content"] if isinstance(m, dict) else m.content
                formatted.append(f"[Source: {src} | Chunk #{idx} | Similarity: {sim}]\n{cnt}")
            return "\n\n---\n\n".join(formatted)
        except ImportError:
            q = db.query(models.DocumentChunk).filter(models.DocumentChunk.content.ilike(f"%{query}%"))
            if source_filename:
                q = q.filter(models.DocumentChunk.source_filename == source_filename)
            chunks = q.limit(min(max(top_k, 1), 10)).all()
            if not chunks:
                return "No matching documents found in the pgvector knowledge base."
            return "\n\n---\n\n".join(
                f"[Source: {c.source_filename} | Chunk #{c.chunk_index}]\n{c.content}"
                for c in chunks
            )
    finally:
        db.close()


@mcp.tool()
def finance_calculator(
    operation: Literal["arithmetic", "roi", "cagr"],
    expression: Optional[str] = None,
    initial_value: Optional[float] = None,
    final_value: Optional[float] = None,
    periods: Optional[int] = None,
) -> str:
    """Perform exact deterministic arithmetic or financial calculations (ROI % or CAGR %).

    Args:
        operation: One of 'arithmetic', 'roi', or 'cagr'.
        expression: Math expression for 'arithmetic', e.g., '(1500 * 4) + 250'.
        initial_value: Starting investment/value for 'roi' or 'cagr'.
        final_value: Ending value for 'roi' or 'cagr'.
        periods: Number of compounding periods/years for 'cagr'.
    """
    try:
        if operation == "arithmetic":
            if not expression:
                return "Error: 'expression' is required when operation='arithmetic'."
            result = _safe_eval_arithmetic(expression)
            return f"Arithmetic result for '{expression}' = {result}"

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

        return f"Unsupported operation: {operation}"
    except Exception as exc:
        return f"Calculation error: {exc}"


@mcp.tool()
def postgres_user_lookup(
    email: Optional[str] = None,
    role: Optional[str] = None,
    active_only: bool = True,
) -> str:
    """Query the PostgreSQL users directory by email substring or functional role.

    Args:
        email: Optional partial or full email address filter.
        role: Optional role filter (e.g., 'member', 'developer', 'ai_engineer', 'admin').
        active_only: If True, returns only active user accounts.
    """
    db = SessionLocal()
    try:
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
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. MCP RESOURCES (Application-Controlled Read-Only Context URIs)
# ---------------------------------------------------------------------------

@mcp.resource("enterprise://platform/summary")
def get_platform_summary() -> str:
    """Read-only summary of registered users, indexed RAG chunks, and logged API calls."""
    db = SessionLocal()
    try:
        user_count = db.query(models.User).count()
        chunk_count = db.query(models.DocumentChunk).count()
        log_count = db.query(models.RequestLog).count()
        return (
            f"Enterprise AI Platform Summary:\n"
            f"- Registered Users: {user_count}\n"
            f"- Indexed RAG Vector Chunks: {chunk_count}\n"
            f"- Authenticated API Audit Logs: {log_count}"
        )
    finally:
        db.close()


@mcp.resource("enterprise://documents/catalog")
def get_ingested_documents_catalog() -> str:
    """List distinct document filenames currently indexed in pgvector."""
    db = SessionLocal()
    try:
        rows = db.query(models.DocumentChunk.source_filename).distinct().all()
        filenames = [r[0] for r in rows]
        if not filenames:
            return "No documents have been ingested into pgvector yet."
        return "Ingested Knowledge Base Documents:\n" + "\n".join(f"- {name}" for name in filenames)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. MCP PROMPTS (User-Controlled Reusable Prompt Templates)
# ---------------------------------------------------------------------------

@mcp.prompt()
def audit_policy_compliance(topic: str) -> str:
    """Generate a structured compliance audit prompt instructing the host LLM to use MCP tools."""
    return (
        f"Please audit our organization's compliance posture regarding '{topic}'.\n"
        f"1. Call the `search_knowledge_base` tool to retrieve our official policy rules on '{topic}'.\n"
        f"2. Call `postgres_user_lookup` to verify active engineering team members and roles.\n"
        f"3. Summarize findings, highlight any policy gaps, and cite exact document chunks."
    )


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    if transport in {"http", "streamable-http"}:
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")

