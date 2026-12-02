import asyncio
import json
import os
import time
from typing import Any, AsyncGenerator, Dict, Type
from fastapi import HTTPException
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from sqlalchemy.orm import Session
from . import models, schemas

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")

SCHEMA_REGISTRY: Dict[str, Type[BaseModel]] = {
    "support_ticket": schemas.SupportTicketExtraction,
    "candidate_profile": schemas.CandidateProfileExtraction,
}

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an enterprise data extraction engine. Extract structured attributes accurately "
            "from the provided text strictly adhering to the target schema. Do not invent facts not present in the input.",
        ),
        ("human", "{raw_text}"),
    ]
)


def _build_chat_model(temperature: float = 0.0, max_tokens: int = 512) -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key in {"sk-your-openai-api-key-here", "your_actual_openai_api_key"}:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured. Set a valid key in .env and restart the API container.",
        )
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
        base_url=base_url,
    )


def extract_structured_data(
    db: Session,
    user_id: int,
    raw_text: str,
    extraction_type: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    target_schema = SCHEMA_REGISTRY.get(extraction_type)
    if target_schema is None:
        raise HTTPException(status_code=400, detail=f"Unsupported extraction_type: {extraction_type}")

    start_time = time.perf_counter()
    llm = _build_chat_model(temperature=temperature, max_tokens=max_tokens)
    structured_llm = llm.with_structured_output(target_schema, include_raw=True)
    chain = EXTRACTION_PROMPT | structured_llm

    try:
        result = chain.invoke({"raw_text": raw_text})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream LLM structured extraction failed: {exc}")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    if result.get("parsing_error") is not None or result.get("parsed") is None:
        raise HTTPException(
            status_code=422,
            detail=f"Model output failed schema validation: {result.get('parsing_error')}",
        )

    parsed_obj: BaseModel = result["parsed"]
    raw_msg = result.get("raw")
    usage = getattr(raw_msg, "usage_metadata", None) or {}

    prompt_tokens = int(usage.get("input_tokens", 0))
    completion_tokens = int(usage.get("output_tokens", 0))
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

    # Persist token telemetry in PostgreSQL
    token_log = models.GenAITokenLog(
        user_id=user_id,
        endpoint="/genai/extract",
        model_name=LLM_MODEL_NAME,
        extraction_type=extraction_type,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=elapsed_ms,
    )
    db.add(token_log)
    db.commit()

    return {
        "extraction_type": extraction_type,
        "extracted_data": parsed_obj.model_dump(),
        "telemetry": {
            "model_used": LLM_MODEL_NAME,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": elapsed_ms,
        },
    }


async def stream_chat_events(
    db: Session,
    user_id: int,
    prompt: str,
    system_prompt: str,
    temperature: float = 0.3,
) -> AsyncGenerator[str, None]:
    start_time = time.perf_counter()
    ttft_ms = None
    chunk_count = 0
    full_response_parts = []

    try:
        llm = _build_chat_model(temperature=temperature, max_tokens=1024)
        chat_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system_prompt}"),
                ("human", "{prompt}"),
            ]
        )
        chain = chat_prompt | llm

        async for chunk in chain.astream({"system_prompt": system_prompt, "prompt": prompt}):
            token_text = chunk.content if hasattr(chunk, "content") else str(chunk)
            if not token_text:
                continue

            if ttft_ms is None:
                ttft_ms = round((time.perf_counter() - start_time) * 1000, 2)

            chunk_count += 1
            full_response_parts.append(token_text)
            event_payload = json.dumps({"type": "token", "content": token_text})
            yield f"data: {event_payload}\n\n"

        total_ms = round((time.perf_counter() - start_time) * 1000, 2)
        approx_completion_tokens = max(1, len("".join(full_response_parts)) // 4)
        approx_prompt_tokens = max(1, (len(system_prompt) + len(prompt)) // 4)

        # Persist streaming telemetry log in PostgreSQL
        token_log = models.GenAITokenLog(
            user_id=user_id,
            endpoint="/genai/chat/stream",
            model_name=LLM_MODEL_NAME,
            extraction_type="sse_stream",
            prompt_tokens=approx_prompt_tokens,
            completion_tokens=approx_completion_tokens,
            total_tokens=approx_prompt_tokens + approx_completion_tokens,
            latency_ms=total_ms,
        )
        db.add(token_log)
        db.commit()

        done_payload = json.dumps(
            {
                "type": "done",
                "ttft_ms": ttft_ms or total_ms,
                "total_latency_ms": total_ms,
                "total_chunks": chunk_count,
                "model_used": LLM_MODEL_NAME,
            }
        )
        yield f"data: {done_payload}\n\n"
        yield "data: [DONE]\n\n"

    except asyncio.CancelledError:
        # Client disconnected mid-stream; exit cleanly
        return
    except Exception as exc:
        detail = getattr(exc, "detail", str(exc))
        err_payload = json.dumps({"type": "error", "detail": detail})
        yield f"data: {err_payload}\n\n"
        yield "data: [DONE]\n\n"