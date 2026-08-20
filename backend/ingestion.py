"""
ingestion.py – Document upload, text extraction, chunking, and embedding.

Extension points (NOT implemented in MVP):
  - TODO (Firecrawl): Replace file upload with web URL ingestion via Firecrawl API.
  - TODO (Images): After extracting pages, run OCR (pytesseract) and caption generation
    on embedded images. Store visual embeddings separately.
  - TODO (Mem0): After ingestion, push key facts to Mem0 memory store.
"""

from __future__ import annotations

import io
import logging
import re
import uuid
from typing import Any

import fitz  # PyMuPDF

from backend.config import get_settings
from backend.database import get_db
from backend.embedding import embed_texts

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Text extraction ───────────────────────────────────────────────

def extract_text_pdf(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """
    Extract text page-by-page from a PDF.

    Returns a list of dicts: {"page_number": int, "text": str}

    TODO (Images): Insert OCR loop here.
        for page in doc:
            images = page.get_images(full=True)
            for img in images:
                # Extract, caption, and embed each image.
                pass
    """
    pages = []
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Cannot open PDF '{filename}': {exc}") from exc

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text and text.strip():
            pages.append({"page_number": page_num, "text": text.strip()})

    doc.close()

    if not pages:
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            "The file may be a scanned PDF. "
            "TODO: Enable OCR support for scanned documents."
        )
    return pages


def extract_text_txt(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Extract text from a plain TXT file. page_number is None."""
    try:
        text = file_bytes.decode("utf-8", errors="replace").strip()
    except Exception as exc:
        raise ValueError(f"Cannot read TXT file '{filename}': {exc}") from exc

    if not text:
        raise ValueError(f"TXT file '{filename}' is empty.")

    return [{"page_number": None, "text": text}]


# ── Chunking ──────────────────────────────────────────────────────

def _split_into_chunks(
    text: str,
    page_number: int | None,
    chunk_size: int = 400,
    overlap: int = 40,
) -> list[dict[str, Any]]:
    """
    Split text into overlapping word-based chunks.

    Strategy:
      1. Split by double-newlines into paragraphs.
      2. Accumulate paragraphs into chunks of ~chunk_size words.
      3. Apply word-level overlap between consecutive chunks.
    """
    # Normalise whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: list[dict[str, Any]] = []
    current_words: list[str] = []

    def flush(words: list[str]) -> None:
        content = " ".join(words).strip()
        if content:
            chunks.append({"page_number": page_number, "content": content})

    for para in paragraphs:
        para_words = para.split()
        current_words.extend(para_words)

        if len(current_words) >= chunk_size:
            flush(current_words[:chunk_size])
            # Keep the overlap tail for the next chunk
            current_words = current_words[chunk_size - overlap :]

    # Flush any remaining words
    if current_words:
        flush(current_words)

    return chunks


# ── Database operations ───────────────────────────────────────────

def _save_document(conn, doc_id: str, filename: str, file_type: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (id, filename, file_type)
            VALUES (%s, %s, %s)
            ON CONFLICT DO NOTHING
            """,
            (doc_id, filename, file_type),
        )


def _save_chunks(conn, chunks_data: list[dict[str, Any]]) -> None:
    with conn.cursor() as cur:
        for item in chunks_data:
            # Convert list[float] → pgvector string  '[0.1,0.2,...]'
            embedding_str = "[" + ",".join(f"{v:.6f}" for v in item["embedding"]) + "]"
            cur.execute(
                """
                INSERT INTO chunks
                    (id, document_id, filename, page_number, chunk_index,
                     content, embedding, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s)
                """,
                (
                    item["id"],
                    item["document_id"],
                    item["filename"],
                    item["page_number"],
                    item["chunk_index"],
                    item["content"],
                    embedding_str,
                    "{}",
                ),
            )


# ── Public API ────────────────────────────────────────────────────

def ingest_file(
    file_bytes: bytes,
    filename: str,
    content_type: str,
) -> dict[str, Any]:
    """
    Full ingestion pipeline:
      1. Extract text.
      2. Chunk text.
      3. Embed chunks.
      4. Store in PostgreSQL.

    Returns a summary dict for the API response.
    """
    # ── Determine file type ───────────────────────────────────────
    lower_name = filename.lower()
    if lower_name.endswith(".pdf") or "pdf" in content_type:
        file_type = "pdf"
        pages = extract_text_pdf(file_bytes, filename)
    elif lower_name.endswith(".txt") or "text" in content_type:
        file_type = "txt"
        pages = extract_text_txt(file_bytes, filename)
    else:
        raise ValueError(
            f"Unsupported file type for '{filename}'. "
            "Please upload a .pdf or .txt file."
        )

    # ── Chunk each page ───────────────────────────────────────────
    doc_id = str(uuid.uuid4())
    all_chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for page in pages:
        page_chunks = _split_into_chunks(
            text=page["text"],
            page_number=page["page_number"],
            chunk_size=settings.CHUNK_SIZE_WORDS,
            overlap=settings.CHUNK_OVERLAP_WORDS,
        )
        for chunk in page_chunks:
            all_chunks.append(
                {
                    "id": str(uuid.uuid4()),
                    "document_id": doc_id,
                    "filename": filename,
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk_index,
                    "content": chunk["content"],
                }
            )
            chunk_index += 1

    if not all_chunks:
        raise ValueError("No text chunks could be created from the uploaded file.")

    # ── Generate embeddings (batch) ───────────────────────────────
    logger.info("Embedding %d chunks for '%s'…", len(all_chunks), filename)
    contents = [c["content"] for c in all_chunks]
    embeddings = embed_texts(contents)

    for chunk, emb in zip(all_chunks, embeddings):
        chunk["embedding"] = emb

    # ── Persist to DB ─────────────────────────────────────────────
    with get_db() as conn:
        _save_document(conn, doc_id, filename, file_type)
        _save_chunks(conn, all_chunks)

    logger.info(
        "Ingested '%s': %d chunks stored (doc_id=%s).",
        filename,
        len(all_chunks),
        doc_id,
    )
    return {
        "document_id": doc_id,
        "filename": filename,
        "chunks_created": len(all_chunks),
        "file_type": file_type,
    }
