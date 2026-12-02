from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Human-readable error explanation")

    model_config = ConfigDict(
        json_schema_extra={"example": {"detail": "User not found"}}
    )


class UserBase(BaseModel):
    email: EmailStr = Field(
        ...,
        description="Unique corporate or team email address used for authentication",
        examples=["ananya.sharma@agilisium.com"],
    )
    full_name: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Full display name of the team member",
        examples=["Ananya Sharma"],
    )
    role: str = Field(
        default="member",
        description="Assigned functional role (e.g., member, developer, ai_engineer, admin)",
        examples=["ai_engineer"],
    )
    is_active: bool = Field(
        default=True,
        description="Indicates whether the user account is active and permitted to authenticate",
    )


class UserCreate(UserBase):
    password: str = Field(
        ...,
        min_length=8,
        description="Plaintext password (minimum 8 characters); hashed via bcrypt before storage",
        examples=["SecureAI#2026"],
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "email": "ananya.sharma@agilisium.com",
                "full_name": "Ananya Sharma",
                "role": "ai_engineer",
                "is_active": True,
                "password": "SecureAI#2026",
            }
        }
    )


class UserUpdate(BaseModel):
    email: Optional[EmailStr] = Field(None, examples=["ananya.updated@agilisium.com"])
    full_name: Optional[str] = Field(
        None, min_length=2, max_length=100, examples=["Ananya S."]
    )
    role: Optional[str] = Field(None, examples=["lead_ai_engineer"])
    is_active: Optional[bool] = Field(None, examples=[True])

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "role": "lead_ai_engineer",
                "is_active": True,
            }
        }
    )


class UserResponse(UserBase):
    id: int = Field(..., description="Auto-incremented primary key identifier", examples=[1])
    created_at: Optional[datetime] = Field(
        default=None,
        description="UTC timestamp when the user record was created",
        examples=["2026-11-23T12:00:00Z"],
    )

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": 1,
                "email": "ananya.sharma@agilisium.com",
                "full_name": "Ananya Sharma",
                "role": "ai_engineer",
                "is_active": True,
                "created_at": "2026-11-23T12:00:00Z",
            }
        },
    )


class Token(BaseModel):
    access_token: str = Field(..., description="Signed JWT Bearer access token")
    token_type: str = Field(default="bearer", description="OAuth2 token scheme type")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
                "token_type": "bearer",
            }
        }
    )


class TokenData(BaseModel):
    email: Optional[str] = None


class RequestLogResponse(BaseModel):
    id: int = Field(..., description="Unique audit log entry ID", examples=[1])
    user_id: int = Field(
        ..., description="ID of the authenticated user who made the request", examples=[1]
    )
    path: str = Field(..., description="Requested URL path", examples=["/users/me"])
    method: str = Field(
        ..., description="HTTP method (GET, POST, PATCH, DELETE)", examples=["GET"]
    )
    status_code: int = Field(
        ..., description="HTTP response status code returned", examples=[200]
    )
    timestamp: datetime = Field(
        ...,
        description="UTC timestamp when the request completed",
        examples=["2026-11-24T10:30:00Z"],
    )

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": 1,
                "user_id": 1,
                "path": "/users/me",
                "method": "GET",
                "status_code": 200,
                "timestamp": "2026-11-24T10:30:00Z",
            }
        },
    )


class ChunkPreview(BaseModel):
    chunk_index: int = Field(..., examples=[0])
    content: str = Field(
        ...,
        examples=[
            "FastAPI is a modern, high-performance web framework for building APIs..."
        ],
    )
    metadata_json: Dict[str, Any] = Field(
        ..., examples=[{"source": "ai_handbook.md", "chunk_index": 0}]
    )


class IngestResponse(BaseModel):
    source_filename: str = Field(..., examples=["ai_handbook.md"])
    chunks_indexed: int = Field(
        ...,
        description="Total number of vector chunks persisted in pgvector",
        examples=[12],
    )
    embedding_dimension: int = Field(default=384, examples=[384])
    sample_chunks: List[ChunkPreview]


class VectorSearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description="Natural language search query",
        examples=["How does OAuth2 token expiration work?"],
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of top matching chunks to retrieve",
        examples=[3],
    )
    source_filename: Optional[str] = Field(
        None,
        description="Optional metadata filter by exact document filename",
        examples=["ai_handbook.md"],
    )


class RetrievedChunk(BaseModel):
    id: int
    source_filename: str
    chunk_index: int
    content: str
    metadata_json: Dict[str, Any]
    similarity_score: float = Field(
        ...,
        description="Cosine similarity score (0.0 to 1.0, higher is more relevant)",
        examples=[0.8642],
    )


class VectorSearchResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        description="Natural language question to answer using ingested documents",
        examples=["What is our engineering policy on API authentication and token expiration?"],
    )
    top_k: int = Field(default=3, ge=1, le=10, examples=[3])
    min_similarity: float = Field(default=0.30, ge=0.0, le=1.0, examples=[0.30])
    source_filename: Optional[str] = Field(None, examples=["engineering_policy.md"])


class AskResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    question: str
    answer: str
    citations: List[RetrievedChunk]
    model_used: str = Field(..., examples=["gpt-4o-mini"])
    latency_ms: float = Field(..., examples=[412.5])


# --- LAB 12: STRUCTURED EXTRACTION & TOKEN TELEMETRY SCHEMAS ---
class SupportTicketExtraction(BaseModel):
    customer_name: Optional[str] = Field(None, description="Name of the customer or reporter if mentioned")
    category: Literal["billing", "authentication", "bug_report", "feature_request", "general"] = Field(
        ..., description="Primary classification category of the support request"
    )
    priority: Literal["low", "medium", "high", "critical"] = Field(
        ..., description="Urgency level inferred from business impact and tone"
    )
    sentiment: Literal["positive", "neutral", "frustrated", "angry"] = Field(
        ..., description="Emotional tone detected in the customer message"
    )
    summary: str = Field(..., description="One-sentence executive summary of the core issue")
    action_items: List[str] = Field(
        default_factory=list,
        description="Concrete engineering or support follow-up steps",
    )


class CandidateProfileExtraction(BaseModel):
    full_name: str = Field(..., description="Full name of the candidate")
    total_years_experience: float = Field(..., ge=0, description="Estimated total years of professional experience")
    primary_skills: List[str] = Field(..., description="Normalized technical skills (e.g., Python, FastAPI, SQL, Docker)")
    highest_education: Optional[str] = Field(None, description="Highest degree and institution if mentioned")
    recommended_track: Literal["data_engineering", "cognitive_ai", "backend_platform", "general"] = Field(
        ..., description="Best-fit engineering track based on skill profile"
    )


class TokenUsageTelemetry(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_used: str = Field(..., examples=["gpt-4o-mini"])
    prompt_tokens: int = Field(..., examples=[142])
    completion_tokens: int = Field(..., examples=[68])
    total_tokens: int = Field(..., examples=[210])
    latency_ms: float = Field(..., examples=[518.4])


class ExtractionRequest(BaseModel):
    raw_text: str = Field(
        ...,
        min_length=15,
        description="Unstructured text (customer email, support ticket, or resume snippet) to parse into structured JSON",
        examples=[
            "Hi team, this is Karthik from FinServe. Our production API started throwing 401 errors on /users/me right after token refresh, blocking 200 analysts! Please investigate urgently."
        ],
    )
    extraction_type: Literal["support_ticket", "candidate_profile"] = Field(
        default="support_ticket",
        description="Target Pydantic schema used to enforce structured output",
        examples=["support_ticket"],
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Sampling temperature (0.0 recommended for deterministic JSON extraction)",
        examples=[0.0],
    )
    max_tokens: int = Field(
        default=512,
        ge=64,
        le=2048,
        description="Upper bound on generated completion tokens",
        examples=[512],
    )


class ExtractionResponse(BaseModel):
    extraction_type: str
    extracted_data: Dict[str, Any]
    telemetry: TokenUsageTelemetry


# --- LAB 13: REAL-TIME SSE TOKEN STREAMING ---
class StreamChatRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=3,
        description="User prompt to stream a real-time response for",
        examples=["Explain how FastAPI async generators enable Server-Sent Events in 4 bullet points."],
    )
    system_prompt: str = Field(
        default="You are a helpful senior AI engineering mentor. Provide clear, concise technical explanations.",
        description="Optional system persona instruction",
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Sampling temperature for response generation",
        examples=[0.3],
    )


# --- LAB 14: STATEFUL MULTI-TURN CHAT MEMORY ---
class ChatSessionCreate(BaseModel):
    title: str = Field(
        default="Architecture Brainstorm",
        max_length=200,
        examples=["FastAPI & RAG Architecture Review"],
    )
    system_prompt: Optional[str] = Field(
        None,
        description="Optional custom system prompt for this conversation session",
        examples=["You are a principal backend architect specializing in Python and distributed systems."],
    )


class ChatMessageItem(BaseModel):
    id: int
    role: str
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatSessionResponse(BaseModel):
    id: int
    title: str
    system_prompt: str
    created_at: datetime
    messages: List[ChatMessageItem] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class ChatTurnRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        description="User message for the current turn",
        examples=["My project codename is Arivu and I am designing an AI training curriculum."],
    )
    max_history_messages: int = Field(
        default=10,
        ge=0,
        le=30,
        description="Sliding window size of prior messages sent to the LLM",
        examples=[10],
    )


class ChatTurnResponse(BaseModel):
    session_id: int
    user_message: str
    ai_reply: str
    history_messages_used: int
    telemetry: TokenUsageTelemetry


# --- LAB 15: LLM FUNCTION & TOOL CALLING AGENT ---
class AgentRequest(BaseModel):
    task: str = Field(
        ...,
        min_length=5,
        description="Complex task or question that may require querying the knowledge base, user directory, or telemetry",
        examples=["Search our engineering policy for token expiration rules and list all active users with role ai_engineer."],
    )
    max_iterations: int = Field(
        default=4,
        ge=1,
        le=6,
        description="Safety ceiling on LLM tool-calling reasoning rounds",
        examples=[4],
    )


class ToolCallTrace(BaseModel):
    tool_name: str = Field(..., examples=["search_knowledge_base"])
    arguments: Dict[str, Any] = Field(..., examples=[{"query": "JWT token expiration policy"}])
    output_preview: str = Field(..., examples=["Found 2 matching chunks from engineering_policy.md..."])


class AgentResponse(BaseModel):
    task: str
    final_answer: str
    tool_calls_executed: List[ToolCallTrace]
    iterations_used: int
    telemetry: TokenUsageTelemetry


# --- LAB 16: AGENTIC AI MULTI-TOOL AGENT & DYNAMIC SELECTION ---
class MultiToolRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=4,
        description="User prompt that may require knowledge search, financial calculation, or PostgreSQL user lookup",
        examples=[
            "Find all active users with role ai_engineer and calculate the total monthly budget if each engineer gets $1,250 for cloud credits."
        ],
    )


class InvokedToolRecord(BaseModel):
    tool_name: str = Field(..., examples=["postgres_user_lookup"])
    arguments: Dict[str, Any] = Field(..., examples=[{"role": "ai_engineer", "active_only": True}])
    output: str = Field(..., examples=["Found 2 active users: Ananya Sharma, Karthik R."])


class MultiToolResponse(BaseModel):
    query: str
    final_answer: str
    selected_tools: List[InvokedToolRecord]
    latency_ms: float


# --- LAB 17: REDIS-BACKED SHORT-TERM AGENT MEMORY ---
class AgentMemoryRequest(BaseModel):
    session_id: str = Field(
        default="sprint-planning-01",
        min_length=2,
        max_length=64,
        description="Client-defined session identifier for grouping short-term conversation turns",
        examples=["sprint-planning-01"],
    )
    query: str = Field(
        ...,
        min_length=2,
        description="Current user message or follow-up instruction",
        examples=["Now multiply that headcount by $1,800 to get our quarterly training budget."],
    )
    max_history_turns: int = Field(
        default=10,
        ge=0,
        le=20,
        description="Maximum number of prior messages injected into the prompt template",
        examples=[10],
    )


class AgentMemoryResponse(BaseModel):
    session_id: str
    query: str
    final_answer: str
    selected_tools: List[InvokedToolRecord]
    history_turns_injected: int
    latency_ms: float


class RedisMemoryInspectResponse(BaseModel):
    session_id: str
    ttl_seconds: int
    message_count: int
    messages: List[Dict[str, Any]]


# --- LAB 18: LANGGRAPH WORKFLOW & CONDITIONAL EDGES ---
class GraphChatRequest(BaseModel):
    session_id: str = Field(default="langgraph-demo-01", examples=["langgraph-demo-01"])
    query: str = Field(
        ...,
        min_length=3,
        description="User request routed through the LangGraph StateGraph workflow",
        examples=["Based on our uploaded policy, what is the token TTL, and how many active developers do we have?"],
    )


class GraphChatResponse(BaseModel):
    session_id: str
    query: str
    intent_category: str = Field(..., examples=["knowledge_rag"])
    execution_path: List[str] = Field(
        ...,
        description="Ordered trace of LangGraph nodes visited during execution",
        examples=[["understand", "rag_retrieval", "agent_reason", "tools", "agent_reason", "final_respond"]],
    )
    final_answer: str
    selected_tools: List[InvokedToolRecord]
    latency_ms: float


class GraphDiagramResponse(BaseModel):
    mermaid: str


# --- LAB 19: AGENT DECISION OBSERVABILITY & AUDIT TRAIL ---
class AgentDecisionLogResponse(BaseModel):
    id: int
    run_id: str = Field(..., examples=["9f8c2a1b4d3e4a118c7e1234567890ab"])
    user_id: int
    session_id: str
    step_order: int
    intent_category: str
    tool_name: str = Field(..., examples=["finance_calculator"])
    tool_input_json: Dict[str, Any]
    tool_output: str
    execution_path: List[str]
    latency_ms: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AgentObservabilitySummary(BaseModel):
    total_agent_runs: int
    total_tool_invocations: int
    avg_run_latency_ms: float
    tool_breakdown: Dict[str, int] = Field(
        ...,
        description="Count of invocations per tool name",
        examples=[{"general_knowledge_search": 14, "finance_calculator": 9, "postgres_user_lookup": 11}],
    )
