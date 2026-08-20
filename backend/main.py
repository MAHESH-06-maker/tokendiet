"""
main.py – FastAPI application entry point.

Serves both the REST API (under /api/) and the frontend static files.
All heavy computation happens in background threads via run_in_executor
to keep the async event loop responsive.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.compressor import compress_context, validate_compression
from backend.config import get_settings
from backend.database import check_db_connection, get_db
from backend.embedding import get_model  # eagerly load on startup
from backend.ingestion import ingest_file
from backend.llm import generate_answer
from backend.metrics import count_tokens, measure_ms
from backend.retrieval import format_chunks_as_context, retrieve_chunks
from backend.schemas import (
    ComparisonRequest,
    ComparisonResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)

# ── Logging ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()

# ── App ───────────────────────────────────────────────────────────
app = FastAPI(
    title="TokenDiet RAG",
    description="Adaptive context compression middleware for RAG pipelines.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serve frontend static files ───────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


@app.on_event("startup")
async def startup_event() -> None:
    """Pre-load the embedding model so first request is not slow."""
    logger.info("Pre-loading embedding model at startup…")
    try:
        get_model()
        logger.info("Embedding model ready.")
    except Exception as exc:
        logger.error("Failed to load embedding model: %s", exc)


# ── Health ────────────────────────────────────────────────────────

@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    db_status = check_db_connection()
    mode = "demo" if settings.demo_mode else "llm"
    return HealthResponse(
        status="ok",
        database=db_status,
        mode=mode,
        embedding_model=settings.EMBEDDING_MODEL,
    )


# ── Upload ────────────────────────────────────────────────────────

@app.post("/api/upload", response_model=UploadResponse, tags=["Ingestion"])
async def upload_file(file: UploadFile = File(...)) -> UploadResponse:
    """
    Upload a PDF or TXT file. Extracts text, chunks, embeds, and stores.
    """
    if file.filename is None or file.filename == "":
        raise HTTPException(status_code=400, detail="No file provided.")

    allowed_types = {"application/pdf", "text/plain"}
    allowed_exts = {".pdf", ".txt"}
    ext = Path(file.filename).suffix.lower()

    if ext not in allowed_exts:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Please upload .pdf or .txt.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = ingest_file(
            file_bytes=content,
            filename=file.filename,
            content_type=file.content_type or "",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during ingestion: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error during ingestion.") from exc

    return UploadResponse(**result)


# ── Internal query pipeline ───────────────────────────────────────

def _run_query_pipeline(
    request: QueryRequest,
    mode_override: str | None = None,
) -> QueryResponse:
    """
    Core pipeline: retrieve → compress → generate answer.

    mode_override forces 'baseline' or 'tokendiet' regardless of
    compression_mode in the request. Used by comparison endpoint.
    """
    total_start = time.perf_counter()
    effective_mode = mode_override or request.compression_mode

    # ── 1. Retrieval ──────────────────────────────────────────────
    with measure_ms() as retrieval_elapsed:
        chunks, _ = retrieve_chunks(request.query, top_k=request.top_k)

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail=(
                "No indexed documents found. "
                "Please upload at least one document before querying."
            ),
        )

    retrieval_latency_ms = retrieval_elapsed[0]
    original_context = format_chunks_as_context(chunks)

    # Build citations from retrieved chunks
    citations = [
        {
            "filename": c["filename"],
            "page_number": c.get("page_number"),
            "chunk_id": str(c["id"]),
            "similarity_score": c.get("similarity_score"),
        }
        for c in chunks
    ]

    # ── 2. Baseline mode (no compression) ─────────────────────────
    if effective_mode == "baseline":
        llm_result = generate_answer(
            query=request.query,
            context=original_context,
            selected_sentences=[],
        )
        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
        original_tokens = count_tokens(original_context)
        return QueryResponse(
            answer=llm_result["answer"],
            citations=citations,
            original_context=original_context,
            compressed_context=original_context,
            selected_sentences=[],
            removed_sentences=[],
            metrics={
                "original_tokens": original_tokens,
                "compressed_tokens": original_tokens,
                "tokens_saved": 0,
                "compression_ratio": 0.0,
                "retrieval_latency_ms": retrieval_latency_ms,
                "compression_latency_ms": 0.0,
                "llm_latency_ms": llm_result["llm_latency_ms"],
                "total_latency_ms": total_latency_ms,
                "compression_skipped": True,
                "fallback_used": False,
                "fallback_reason": None,
                "compression_reason": "baseline_mode",
            },
            demo_mode=llm_result["demo_mode"],
            mode_used="baseline",
        )

    # ── 3. TokenDiet mode: compress ───────────────────────────────
    with measure_ms() as compression_elapsed:
        comp_result = compress_context(
            query=request.query,
            retrieved_chunks=chunks,
            max_context_tokens=request.max_context_tokens,
            mode=request.compression_mode,
        )

    compression_latency_ms = compression_elapsed[0]

    # ── 4. Quality Guardian ───────────────────────────────────────
    is_valid, validation_reason = validate_compression(
        query=request.query,
        original_context=original_context,
        compression_result=comp_result,
    )

    fallback_used = False
    fallback_reason = None
    final_context = comp_result["compressed_text"]
    final_selected = comp_result["selected_sentences"]

    if not is_valid:
        fallback_used = True
        fallback_reason = validation_reason
        final_context = original_context
        final_selected = []
        logger.warning(
            "Compression validation failed (%s). Falling back to original context.",
            validation_reason,
        )

    # ── 5. Generate answer ────────────────────────────────────────
    llm_result = generate_answer(
        query=request.query,
        context=final_context,
        selected_sentences=final_selected,
    )

    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

    # ── 6. Log to DB (non-blocking, best-effort) ──────────────────
    try:
        _log_compression(
            query=request.query,
            original_tokens=comp_result["original_tokens"],
            compressed_tokens=comp_result["compressed_tokens"],
            compression_ratio=comp_result["compression_ratio"],
            retrieval_latency_ms=retrieval_latency_ms,
            compression_latency_ms=compression_latency_ms,
            llm_latency_ms=llm_result["llm_latency_ms"],
            total_latency_ms=total_latency_ms,
            compression_skipped=comp_result["reason"] not in ("compression_applied", "always_compress_requested"),
            fallback_used=fallback_used,
        )
    except Exception as exc:
        logger.warning("Failed to write compression log: %s", exc)

    return QueryResponse(
        answer=llm_result["answer"],
        citations=citations,
        original_context=original_context,
        compressed_context=final_context,
        selected_sentences=comp_result["selected_sentences"],
        removed_sentences=comp_result["removed_sentences"],
        metrics={
            "original_tokens": comp_result["original_tokens"],
            "compressed_tokens": comp_result["compressed_tokens"] if not fallback_used else comp_result["original_tokens"],
            "tokens_saved": comp_result["tokens_saved"] if not fallback_used else 0,
            "compression_ratio": comp_result["compression_ratio"] if not fallback_used else 0.0,
            "retrieval_latency_ms": retrieval_latency_ms,
            "compression_latency_ms": compression_latency_ms,
            "llm_latency_ms": llm_result["llm_latency_ms"],
            "total_latency_ms": total_latency_ms,
            "compression_skipped": comp_result["reason"] not in ("compression_applied", "always_compress_requested"),
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "compression_reason": comp_result["reason"],
        },
        demo_mode=llm_result["demo_mode"],
        mode_used="tokendiet",
    )


def _log_compression(
    query: str,
    original_tokens: int,
    compressed_tokens: int,
    compression_ratio: float,
    retrieval_latency_ms: float,
    compression_latency_ms: float,
    llm_latency_ms: float,
    total_latency_ms: float,
    compression_skipped: bool,
    fallback_used: bool,
) -> None:
    import uuid
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO compression_logs
                    (id, query, original_tokens, compressed_tokens,
                     compression_ratio, retrieval_latency_ms,
                     compression_latency_ms, llm_latency_ms,
                     total_latency_ms, compression_skipped, fallback_used)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    query[:500],
                    original_tokens,
                    compressed_tokens,
                    compression_ratio,
                    retrieval_latency_ms,
                    compression_latency_ms,
                    llm_latency_ms,
                    total_latency_ms,
                    compression_skipped,
                    fallback_used,
                ),
            )


# ── Query endpoint ────────────────────────────────────────────────

@app.post("/api/query", response_model=QueryResponse, tags=["Query"])
def query(request: QueryRequest) -> QueryResponse:
    """
    Main RAG query endpoint.

    compression_mode:
      - 'auto'    : compress only if context exceeds threshold
      - 'always'  : always compress
      - 'bypass'  : skip compression (same as baseline)
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return _run_query_pipeline(request)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during query: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error.") from exc


# ── Comparison endpoint ───────────────────────────────────────────

@app.post("/api/compare", response_model=ComparisonResponse, tags=["Query"])
def compare(request: ComparisonRequest) -> ComparisonResponse:
    """
    Run both Baseline and TokenDiet pipelines for the same query.

    NOTE: This endpoint runs TWO full pipelines and is for evaluation only.
    Normal use should call /api/query with the chosen mode.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    base_req = QueryRequest(
        query=request.query,
        compression_mode="bypass",
        max_context_tokens=request.max_context_tokens,
        top_k=request.top_k,
    )
    td_req = QueryRequest(
        query=request.query,
        compression_mode="auto",
        max_context_tokens=request.max_context_tokens,
        top_k=request.top_k,
    )

    try:
        baseline_result = _run_query_pipeline(base_req, mode_override="baseline")
        tokendiet_result = _run_query_pipeline(td_req)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Comparison error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error.") from exc

    token_savings = (
        baseline_result.metrics.original_tokens
        - tokendiet_result.metrics.compressed_tokens
    )
    latency_overhead = (
        tokendiet_result.metrics.total_latency_ms
        - baseline_result.metrics.total_latency_ms
    )

    return ComparisonResponse(
        baseline=baseline_result,
        tokendiet=tokendiet_result,
        token_savings=token_savings,
        latency_overhead_ms=latency_overhead,
        explanation=(
            "Comparison mode ran both pipelines for evaluation. "
            "In production, use a single pipeline via /api/query."
        ),
    )


# ── Frontend ──────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


# Mount static assets (js, css) after the route so the route takes priority
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


# ── Dev runner ────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.DEBUG,
    )
