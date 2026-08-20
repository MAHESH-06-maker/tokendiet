-- ─────────────────────────────────────────────────────────────────
-- TokenDiet RAG – Database Initialisation
-- ─────────────────────────────────────────────────────────────────

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ── Documents table ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename    TEXT NOT NULL,
    file_type   TEXT NOT NULL,               -- 'pdf' | 'txt'
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

-- ── Chunks table ──────────────────────────────────────────────────
-- Stores text chunks with their vector embeddings.
-- embedding dimension = 384 (all-MiniLM-L6-v2)
CREATE TABLE IF NOT EXISTS chunks (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    filename     TEXT NOT NULL,
    page_number  INTEGER,                     -- NULL for TXT files
    chunk_index  INTEGER NOT NULL,
    content      TEXT NOT NULL,
    embedding    VECTOR(384),                 -- adjust if model changes
    metadata     JSONB DEFAULT '{}',
    created_at   TIMESTAMPTZ DEFAULT NOW()
);

-- Index for fast cosine similarity search (exact for MVP)
-- For large datasets, switch to: CREATE INDEX ON chunks USING ivfflat (embedding vector_cosine_ops);
-- Kept as btree on chunk_index for document ordering.
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_created_at  ON chunks(created_at);

-- ── Compression logs table ────────────────────────────────────────
CREATE TABLE IF NOT EXISTS compression_logs (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query                 TEXT NOT NULL,
    original_tokens       INTEGER,
    compressed_tokens     INTEGER,
    compression_ratio     FLOAT,
    retrieval_latency_ms  FLOAT,
    compression_latency_ms FLOAT,
    llm_latency_ms        FLOAT,
    total_latency_ms      FLOAT,
    compression_skipped   BOOLEAN DEFAULT FALSE,
    fallback_used         BOOLEAN DEFAULT FALSE,
    created_at            TIMESTAMPTZ DEFAULT NOW()
);

-- ── Extension-point comments ──────────────────────────────────────
-- TODO (Mem0): Add a 'memories' table to store user-session facts.
-- TODO (Images): Add an 'image_assets' table with caption + visual_embedding VECTOR(512).
-- TODO (Firecrawl): Add a 'web_sources' table to track crawled URLs and their ingestion status.
