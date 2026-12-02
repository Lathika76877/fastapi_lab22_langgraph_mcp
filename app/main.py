from datetime import timedelta
from typing import Dict, List, Optional
from fastapi import Depends, FastAPI, File, HTTPException, Path, Query, Response, UploadFile, status
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from . import agent_memory, agent_service, agentic_tools, cache, chat_memory, crud, genai_service, langgraph_agent, models, rag_service, schemas, security
from .database import engine, get_db
from .middleware import AuthRequestLoggingMiddleware

with engine.begin() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
models.Base.metadata.create_all(bind=engine)
with engine.begin() as conn:
    conn.execute(
        text(
            "CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
        )
    )

TAGS_METADATA = [
    {
        "name": "Authentication",
        "description": "OAuth2 Password Flow endpoints for exchanging user credentials for signed JWT Bearer tokens.",
    },
    {
        "name": "Users",
        "description": "User lifecycle management: self-registration, authenticated profile inspection, and CRUD operations.",
    },
    {
        "name": "Monitoring",
        "description": "Auth-aware request audit logs captured automatically by HTTP middleware.",
    },
    {
        "name": "RAG Knowledge Base",
        "description": "Document ingestion, recursive text chunking, pgvector indexing, semantic retrieval, and grounded Q&A.",
    },
    {
        "name": "Generative AI Services",
        "description": "Structured JSON extraction, token telemetry, streaming chat, multi-turn memory, and tool-calling agents.",
    },
    {
        "name": "Agentic AI Workflows",
        "description": "Multi-tool autonomous agents, Redis short-term memory, LangGraph state machines, and decision observability.",
    },
]

API_DESCRIPTION = """
### AI Engineering Track — Core Backend Service

This service provides **OAuth2-secured User Management, RAG Knowledge Base Q&A, Generative AI & Agentic AI Workflows** built with FastAPI, PostgreSQL (`pgvector`), SQLAlchemy, Redis, LangChain, and LangGraph.

#### Authentication Workflow
1. Register an account via **`POST /users/`**.
2. Click the **Authorize** button (top right) or call **`POST /login`** with your email as `username` and password.
3. All padlock-protected endpoints automatically receive `Authorization: Bearer <token>`.
"""

app = FastAPI(
    title="AI Engineering Track — User, RAG, GenAI & Agentic API",
    description=API_DESCRIPTION,
    version="12.0.0",
    contact={
        "name": "AI Engineering & KMD Team",
        "email": "ai-track-support@example.com",
    },
    license_info={
        "name": "Internal Training License",
    },
    openapi_tags=TAGS_METADATA,
    docs_url=None,
    redoc_url="/redoc",
)

app.add_middleware(AuthRequestLoggingMiddleware)
app.mount("/static", StaticFiles(directory="static", check_dir=False), name="static")


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html() -> HTMLResponse:
    html = get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title="AI Track API Portal — Interactive Swagger Docs",
        swagger_favicon_url="/static/team-logo.svg",
        swagger_ui_parameters={
            "persistAuthorization": True,
            "displayRequestDuration": True,
            "filter": True,
            "docExpansion": "list",
        },
    )
    custom_branding = """
    <style>
      .swagger-ui .topbar { background-color: #0F172A; padding: 10px 0; }
      .swagger-ui .topbar .link img { display: none; }
      .swagger-ui .topbar .link::before {
        content: "";
        display: inline-block;
        width: 220px;
        height: 44px;
        background: url('/static/team-logo.svg') no-repeat center center;
        background-size: contain;
      }
    </style>
    """
    body = html.body.decode("utf-8").replace("</head>", f"{custom_branding}</head>")
    return HTMLResponse(content=body, status_code=200)


# 0. AUTHENTICATION: LOGIN & TOKEN ISSUANCE
@app.post(
    "/login",
    response_model=schemas.Token,
    tags=["Authentication"],
    summary="Authenticate user & issue JWT access token",
    description=(
        "Validates form-encoded email (`username`) and `password` credentials against PostgreSQL "
        "and returns a time-bound **JWT Bearer access token** valid for 30 minutes."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Invalid email or password"},
    },
)
def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    user = crud.authenticate_user(
        db, email=form_data.username, password=form_data.password
    )
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=security.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = security.create_access_token(
        data={"sub": user.email}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


# 1. PUBLIC REGISTRATION
@app.post(
    "/users/",
    response_model=schemas.UserResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Users"],
    summary="Register a new user account",
    description=(
        "Creates a new user record in PostgreSQL. Validates email uniqueness, hashes the plaintext "
        "password with **bcrypt**, and returns the sanitized user profile."
    ),
    responses={
        400: {"model": schemas.ErrorResponse, "description": "Email address already registered"},
    },
)
def create_user(user: schemas.UserCreate, db: Session = Depends(get_db)):
    db_user = crud.get_user_by_email(db, email=user.email)
    if db_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )
    return crud.create_user(db=db, user=user)


# 2. PROTECTED: CURRENT AUTHENTICATED USER
@app.get(
    "/users/me",
    response_model=schemas.UserResponse,
    tags=["Users"],
    summary="Get current authenticated user's profile",
    description="Decodes the active Bearer JWT token and returns the profile of the logged-in user.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Missing or invalid Bearer token"},
    },
)
def read_users_me(
    current_user: models.User = Depends(security.get_current_active_user),
):
    return current_user


# 3. PROTECTED: READ ALL USERS
@app.get(
    "/users/",
    response_model=List[schemas.UserResponse],
    tags=["Users"],
    summary="List registered users (paginated)",
    description="Retrieves a paginated list of users from PostgreSQL. Requires a valid Bearer token.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def read_users(
    skip: int = Query(0, ge=0, description="Number of records to skip for pagination", examples=[0]),
    limit: int = Query(100, ge=1, le=500, description="Maximum number of user records to return", examples=[25]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return crud.get_users(db, skip=skip, limit=limit)


# 4. PROTECTED: READ SINGLE USER (REDIS CACHE-ASIDE)
@app.get(
    "/users/{user_id}",
    response_model=schemas.UserResponse,
    tags=["Users"],
    summary="Retrieve a specific user by ID (Redis Cached)",
    description=(
        "Implements the **Cache-Aside** pattern using Redis (`user:profile:{user_id}`, TTL 300s). "
        "Inspect the `X-Cache` response header (`HIT` vs `MISS`) to verify cache behavior."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        404: {"model": schemas.ErrorResponse, "description": "User ID not found"},
    },
)
def read_user(
    response: Response,
    user_id: int = Path(..., gt=0, description="Unique integer ID of the user", examples=[1]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    cached_user = cache.get_cached_user(user_id)
    if cached_user is not None:
        response.headers["X-Cache"] = "HIT"
        return cached_user

    db_user = crud.get_user(db, user_id=user_id)
    if db_user is None:
        raise HTTPException(status_code=404, detail="User not found")

    user_schema = schemas.UserResponse.model_validate(db_user)
    cache.set_cached_user(user_id, user_schema.model_dump(mode="json"))
    response.headers["X-Cache"] = "MISS"
    return user_schema


# 5. PROTECTED: UPDATE USER (INVALIDATES CACHE)
@app.patch(
    "/users/{user_id}",
    response_model=schemas.UserResponse,
    tags=["Users"],
    summary="Partially update an existing user (Invalidates Cache)",
    description="Updates user fields in PostgreSQL and invalidates `user:profile:{user_id}` in Redis.",
    responses={
        400: {"model": schemas.ErrorResponse, "description": "Updated email already in use"},
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        404: {"model": schemas.ErrorResponse, "description": "User ID not found"},
    },
)
def update_user(
    user_update: schemas.UserUpdate,
    user_id: int = Path(..., gt=0, description="Unique integer ID of the user to update", examples=[1]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    db_user = crud.get_user(db, user_id=user_id)
    if db_user is None:
        raise HTTPException(status_code=404, detail="User not found")
    if user_update.email and user_update.email != db_user.email:
        if crud.get_user_by_email(db, email=user_update.email):
            raise HTTPException(status_code=400, detail="Email already in use")

    updated_user = crud.update_user(db=db, db_user=db_user, user_update=user_update)
    cache.invalidate_user_cache(user_id)
    return updated_user


# 6. PROTECTED: DELETE USER (INVALIDATES CACHE)
@app.delete(
    "/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Users"],
    summary="Delete a user account (Invalidates Cache)",
    description="Deletes the user from PostgreSQL and evicts `user:profile:{user_id}` from Redis.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        404: {"model": schemas.ErrorResponse, "description": "User ID not found"},
    },
)
def delete_user(
    user_id: int = Path(..., gt=0, description="Unique integer ID of the user to delete", examples=[1]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    db_user = crud.get_user(db, user_id=user_id)
    if db_user is None:
        raise HTTPException(status_code=404, detail="User not found")
    crud.delete_user(db=db, db_user=db_user)
    cache.invalidate_user_cache(user_id)
    return None


# 7. PROTECTED: INSPECT AUTHENTICATED REQUEST AUDIT LOGS
@app.get(
    "/logs/",
    response_model=List[schemas.RequestLogResponse],
    tags=["Monitoring"],
    summary="Retrieve authenticated request audit logs",
    description=(
        "Returns recent HTTP requests made by authenticated users, recorded automatically by "
        "`AuthRequestLoggingMiddleware` into PostgreSQL."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def read_request_logs(
    user_id: Optional[int] = Query(
        None, gt=0, description="Optional filter to view logs for a specific user ID", examples=[1]
    ),
    skip: int = Query(0, ge=0, description="Number of log records to skip", examples=[0]),
    limit: int = Query(50, ge=1, le=200, description="Maximum number of log records to return", examples=[20]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return crud.get_request_logs(db, skip=skip, limit=limit, user_id=user_id)


# 8. PROTECTED: INGEST DOCUMENT INTO PGVECTOR
@app.post(
    "/rag/ingest",
    response_model=schemas.IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["RAG Knowledge Base"],
    summary="Upload, chunk & embed a document into pgvector",
    description=(
        "Accepts a `.txt`, `.md`, or `.pdf` file, splits text into overlapping 500-character chunks via "
        "LangChain `RecursiveCharacterTextSplitter`, generates 384-dim embeddings, and stores vectors in PostgreSQL."
    ),
    responses={
        400: {"model": schemas.ErrorResponse, "description": "Unsupported or empty file"},
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
async def ingest_document_endpoint(
    file: UploadFile = File(
        ..., description="Knowledge base document (.txt, .md, or .pdf)"
    ),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    chunks = await rag_service.ingest_document(
        db=db, file=file, user_id=current_user.id
    )
    sample_previews = [
        schemas.ChunkPreview(
            chunk_index=c.chunk_index,
            content=c.content,
            metadata_json=c.metadata_json,
        )
        for c in chunks[:3]
    ]
    return schemas.IngestResponse(
        source_filename=file.filename or "untitled.txt",
        chunks_indexed=len(chunks),
        embedding_dimension=rag_service.EMBEDDING_DIM,
        sample_chunks=sample_previews,
    )


# 9. PROTECTED: SEMANTIC VECTOR SEARCH PREVIEW
@app.post(
    "/rag/search",
    response_model=schemas.VectorSearchResponse,
    tags=["RAG Knowledge Base"],
    summary="Retrieve top-k semantically similar chunks from pgvector",
    description=(
        "Embeds the user's natural language query and executes cosine similarity search (`<=>`) "
        "against `document_chunks` with optional `source_filename` metadata filtering."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def search_knowledge_base(
    payload: schemas.VectorSearchRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    matches = rag_service.search_similar_chunks(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        source_filename=payload.source_filename,
    )
    return schemas.VectorSearchResponse(query=payload.query, results=matches)


# 10. PROTECTED: END-TO-END RAG QUESTION ANSWERING
@app.post(
    "/rag/ask",
    response_model=schemas.AskResponse,
    tags=["RAG Knowledge Base"],
    summary="Ask a question grounded in the ingested pgvector knowledge base",
    description=(
        "Retrieves top-k relevant chunks from PostgreSQL (`pgvector`), filters by `min_similarity`, "
        "and generates a grounded answer with verifiable source citations using a LangChain LCEL chain."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        502: {"model": schemas.ErrorResponse, "description": "Upstream LLM provider error"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
def ask_knowledge_base(
    payload: schemas.AskRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return rag_service.answer_question(
        db=db,
        question=payload.question,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        source_filename=payload.source_filename,
    )


# 11. PROTECTED: STRUCTURED OUTPUT EXTRACTION
@app.post(
    "/genai/extract",
    response_model=schemas.ExtractionResponse,
    tags=["Generative AI Services"],
    summary="Extract strictly validated JSON from unstructured text",
    description=(
        "Uses LangChain `with_structured_output(..., include_raw=True)` to convert unstructured text into "
        "validated Pydantic models (`support_ticket` or `candidate_profile`) and logs token usage."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        422: {"model": schemas.ErrorResponse, "description": "LLM output failed Pydantic schema validation"},
        502: {"model": schemas.ErrorResponse, "description": "Upstream LLM provider error"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
def extract_structured_endpoint(
    payload: schemas.ExtractionRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return genai_service.extract_structured_data(
        db=db,
        user_id=current_user.id,
        raw_text=payload.raw_text,
        extraction_type=payload.extraction_type,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )


# 12. PROTECTED: GENAI TOKEN USAGE TELEMETRY
@app.get(
    "/genai/usage",
    tags=["Generative AI Services"],
    summary="Inspect cumulative GenAI token consumption for the current user",
    description="Aggregates prompt_tokens, completion_tokens, and total_tokens from `genai_token_logs`.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def get_genai_token_usage(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    logs = (
        db.query(models.GenAITokenLog)
        .filter(models.GenAITokenLog.user_id == current_user.id)
        .all()
    )
    return {
        "user_id": current_user.id,
        "total_requests": len(logs),
        "total_prompt_tokens": sum(item.prompt_tokens for item in logs),
        "total_completion_tokens": sum(item.completion_tokens for item in logs),
        "total_tokens": sum(item.total_tokens for item in logs),
    }


# 13. PROTECTED: REAL-TIME SSE TOKEN STREAMING
@app.post(
    "/genai/chat/stream",
    tags=["Generative AI Services"],
    summary="Stream LLM response tokens in real time via Server-Sent Events (SSE)",
    description=(
        "Streams incremental JSON token frames (`text/event-stream`) using LangChain `astream()` "
        "and concludes with a `done` telemetry frame reporting Time-To-First-Token (`ttft_ms`)."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
async def stream_chat_endpoint(
    payload: schemas.StreamChatRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    generator = genai_service.stream_chat_events(
        db=db,
        user_id=current_user.id,
        prompt=payload.prompt,
        system_prompt=payload.system_prompt,
        temperature=payload.temperature,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# 14. PROTECTED: CREATE MULTI-TURN CHAT SESSION
@app.post(
    "/genai/sessions",
    response_model=schemas.ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Generative AI Services"],
    summary="Create a new stateful multi-turn chat session",
    description="Initializes a persistent conversation session in PostgreSQL scoped to the authenticated user.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def create_chat_session(
    payload: schemas.ChatSessionCreate,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    session_kwargs = {
        "user_id": current_user.id,
        "title": payload.title,
    }
    if payload.system_prompt:
        session_kwargs["system_prompt"] = payload.system_prompt

    db_session = models.ChatSession(**session_kwargs)
    db.add(db_session)
    db.commit()
    db.refresh(db_session)
    return db_session


# 15. PROTECTED: SEND TURN IN MULTI-TURN CHAT SESSION
@app.post(
    "/genai/sessions/{session_id}/messages",
    response_model=schemas.ChatTurnResponse,
    tags=["Generative AI Services"],
    summary="Send a message in a stateful conversation session",
    description=(
        "Verifies session ownership, loads up to `max_history_messages` prior turns from Redis/PostgreSQL, "
        "generates a context-aware reply via LangChain `MessagesPlaceholder`, and persists both messages."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        404: {"model": schemas.ErrorResponse, "description": "Chat session not found"},
        502: {"model": schemas.ErrorResponse, "description": "Upstream LLM provider error"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
def post_chat_session_message(
    payload: schemas.ChatTurnRequest,
    session_id: int = Path(..., gt=0, description="Unique integer ID of the chat session", examples=[1]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    session = chat_memory.get_user_session_or_404(db, session_id=session_id, user_id=current_user.id)
    return chat_memory.send_chat_turn(
        db=db,
        session=session,
        user_id=current_user.id,
        user_message=payload.message,
        max_history_messages=payload.max_history_messages,
    )


# 16. PROTECTED: RETRIEVE FULL SESSION HISTORY
@app.get(
    "/genai/sessions/{session_id}",
    response_model=schemas.ChatSessionResponse,
    tags=["Generative AI Services"],
    summary="Retrieve full message history for a chat session",
    description="Returns session metadata and ordered message turns if owned by the current user.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        404: {"model": schemas.ErrorResponse, "description": "Chat session not found"},
    },
)
def get_chat_session(
    session_id: int = Path(..., gt=0, description="Unique integer ID of the chat session", examples=[1]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return chat_memory.get_user_session_or_404(db, session_id=session_id, user_id=current_user.id)


# 17. PROTECTED: DELETE CHAT SESSION & EVICT REDIS CACHE
@app.delete(
    "/genai/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Generative AI Services"],
    summary="Delete a chat session and evict its Redis cache",
    description="Deletes the session and its messages from PostgreSQL and removes `chat:session:{session_id}` from Redis.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        404: {"model": schemas.ErrorResponse, "description": "Chat session not found"},
    },
)
def delete_chat_session(
    session_id: int = Path(..., gt=0, description="Unique integer ID of the chat session", examples=[1]),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    session = chat_memory.get_user_session_or_404(db, session_id=session_id, user_id=current_user.id)
    chat_memory.delete_user_session(db, session=session)
    return None


# 18. PROTECTED: AUTONOMOUS TOOL-CALLING AGENT
@app.post(
    "/genai/agent",
    response_model=schemas.AgentResponse,
    tags=["Generative AI Services"],
    summary="Execute an autonomous LLM agent with enterprise tool calling",
    description=(
        "Binds `search_knowledge_base`, `lookup_team_directory`, and `get_platform_telemetry` tools to the LLM "
        "and runs a bounded reasoning loop returning the synthesized answer and full tool execution trace."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        502: {"model": schemas.ErrorResponse, "description": "Upstream LLM provider error"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
def run_agent_endpoint(
    payload: schemas.AgentRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return agent_service.run_tool_calling_agent(
        db=db,
        current_user=current_user,
        task=payload.task,
        max_iterations=payload.max_iterations,
    )


# 19. PROTECTED: MULTI-TOOL DYNAMIC AGENT
@app.post(
    "/agent/tools-chat",
    response_model=schemas.MultiToolResponse,
    tags=["Agentic AI Workflows"],
    summary="Run multi-tool agent with dynamic tool selection",
    description=(
        "Dynamically routes user queries across `general_knowledge_search`, `finance_calculator`, "
        "and `postgres_user_lookup` tools and returns the synthesized answer with tool execution trace."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        502: {"model": schemas.ErrorResponse, "description": "Upstream LLM provider error"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
def run_multi_tool_agent(
    payload: schemas.MultiToolRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return agentic_tools.execute_multi_tool_query(db=db, query=payload.query)


# 20. PROTECTED: MULTI-TOOL AGENT WITH REDIS SHORT-TERM MEMORY
@app.post(
    "/agent/memory-chat",
    response_model=schemas.AgentMemoryResponse,
    tags=["Agentic AI Workflows"],
    summary="Run multi-tool agent with Redis-backed short-term session memory",
    description=(
        "Fetches user-scoped short-term conversation turns from Redis (`agent:memory:{user_id}:{session_id}`), "
        "injects them via `MessagesPlaceholder('chat_history')`, invokes the multi-tool agent, and updates Redis with a 1800s sliding TTL."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        502: {"model": schemas.ErrorResponse, "description": "Upstream LLM provider error"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
def run_memory_enabled_agent(
    payload: schemas.AgentMemoryRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return agent_memory.run_agent_with_redis_memory(
        db=db,
        user_id=current_user.id,
        session_id=payload.session_id,
        query=payload.query,
        max_history_turns=payload.max_history_turns,
    )


# 21. PROTECTED: INSPECT REDIS SHORT-TERM AGENT MEMORY
@app.get(
    "/agent/memory/{session_id}",
    response_model=schemas.RedisMemoryInspectResponse,
    tags=["Agentic AI Workflows"],
    summary="Inspect active turns and remaining TTL in Redis short-term memory",
    description="Reads stored messages and remaining TTL for `agent:memory:{user_id}:{session_id}`.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        503: {"model": schemas.ErrorResponse, "description": "Redis memory unavailable"},
    },
)
def inspect_agent_memory(
    session_id: str = Path(..., min_length=2, max_length=64, examples=["sprint-planning-01"]),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return agent_memory.inspect_short_term_memory(user_id=current_user.id, session_id=session_id)


# 22. PROTECTED: CLEAR REDIS SHORT-TERM AGENT MEMORY
@app.delete(
    "/agent/memory/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Agentic AI Workflows"],
    summary="Clear a session's short-term memory from Redis",
    description="Deletes `agent:memory:{user_id}:{session_id}` from Redis.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def clear_agent_memory(
    session_id: str = Path(..., min_length=2, max_length=64, examples=["sprint-planning-01"]),
    current_user: models.User = Depends(security.get_current_active_user),
):
    agent_memory.clear_short_term_memory(user_id=current_user.id, session_id=session_id)
    return None


# 23. PROTECTED: LANGGRAPH STATEGRAPH ASSISTANT WORKFLOW
@app.post(
    "/agent/graph",
    response_model=schemas.GraphChatResponse,
    tags=["Agentic AI Workflows"],
    summary="Execute full assistant workflow via compiled LangGraph StateGraph",
    description=(
        "Orchestrates intent classification (`understand`), conditional RAG retrieval (`rag_retrieval`), "
        "tool-calling loop (`agent_reason` <-> `tools`), and response synthesis (`final_respond`) with Redis session memory."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
        502: {"model": schemas.ErrorResponse, "description": "Upstream LLM or LangGraph error"},
        503: {"model": schemas.ErrorResponse, "description": "LLM API key not configured"},
    },
)
def run_langgraph_workflow(
    payload: schemas.GraphChatRequest,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    return langgraph_agent.run_langgraph_assistant(
        db=db,
        user_id=current_user.id,
        session_id=payload.session_id,
        query=payload.query,
    )


# 24. PROTECTED: MERMAID TOPOLOGY DIAGRAM FOR COMPILED LANGGRAPH
@app.get(
    "/agent/graph/diagram",
    response_model=schemas.GraphDiagramResponse,
    tags=["Agentic AI Workflows"],
    summary="Export compiled LangGraph StateGraph as a Mermaid flowchart",
    description="Returns the auto-generated Mermaid diagram definition showing all nodes and conditional edges.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def get_langgraph_diagram(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    graph = langgraph_agent.build_assistant_graph(db)
    return {"mermaid": graph.get_graph().draw_mermaid()}


# 25. PROTECTED: QUERY AGENT DECISION TRACES
@app.get(
    "/agent/traces",
    response_model=List[schemas.AgentDecisionLogResponse],
    tags=["Agentic AI Workflows"],
    summary="Inspect persisted agent tool-selection and execution traces",
    description=(
        "Retrieves granular agent decision logs (`run_id`, `step_order`, `tool_name`, `tool_input_json`, "
        "`tool_output`, and `execution_path`) from PostgreSQL with optional session and tool filters."
    ),
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def list_agent_decision_traces(
    session_id: Optional[str] = Query(None, description="Filter traces by session_id", examples=["langgraph-demo-01"]),
    tool_name: Optional[str] = Query(None, description="Filter traces by tool name", examples=["finance_calculator"]),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    q = db.query(models.AgentDecisionLog)
    if current_user.role != "admin":
        q = q.filter(models.AgentDecisionLog.user_id == current_user.id)
    if session_id:
        q = q.filter(models.AgentDecisionLog.session_id == session_id)
    if tool_name:
        q = q.filter(models.AgentDecisionLog.tool_name == tool_name)
    return q.order_by(models.AgentDecisionLog.id.desc()).offset(skip).limit(limit).all()


# 26. PROTECTED: AGENT OBSERVABILITY SUMMARY
@app.get(
    "/agent/traces/summary",
    response_model=schemas.AgentObservabilitySummary,
    tags=["Agentic AI Workflows"],
    summary="Aggregate agent tool invocation counts and average latency",
    description="Summarizes total agent runs, tool usage frequency, and average execution latency.",
    responses={
        401: {"model": schemas.ErrorResponse, "description": "Unauthorized access"},
    },
)
def get_agent_observability_summary(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(security.get_current_active_user),
):
    q = db.query(models.AgentDecisionLog)
    if current_user.role != "admin":
        q = q.filter(models.AgentDecisionLog.user_id == current_user.id)
    rows = q.all()

    run_latencies: Dict[str, float] = {}
    tool_counts: Dict[str, int] = {}
    tool_invocations = 0

    for r in rows:
        run_latencies[r.run_id] = r.latency_ms
        if r.tool_name != "direct_response_no_tool":
            tool_invocations += 1
            tool_counts[r.tool_name] = tool_counts.get(r.tool_name, 0) + 1

    total_runs = len(run_latencies)
    avg_latency = round(sum(run_latencies.values()) / total_runs, 2) if total_runs else 0.0

    return {
        "total_agent_runs": total_runs,
        "total_tool_invocations": tool_invocations,
        "avg_run_latency_ms": avg_latency,
        "tool_breakdown": tool_counts,
    }
