package com.repcheck.embedding

/**
 * An input text is empty or whitespace-only — Ollama rejects empty `input` strings with an opaque 400, so the guard
 * fires BEFORE the wire call. An empty section reaching the embedder is an upstream bug in this library's loud
 * contract; callers wanting skip-semantics (the ingestion pipeline) pre-filter and reinsert positionally.
 */
final case class EmbeddingInputEmpty(index: Int)
    extends Exception(
      s"Ollama /api/embed input at index $index is empty or whitespace-only; filter upstream — Ollama rejects it"
    )
