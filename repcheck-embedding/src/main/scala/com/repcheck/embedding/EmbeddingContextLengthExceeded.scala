package com.repcheck.embedding

/**
 * The model's context window rejected the input (HTTP 400 whose body names "context length"). Deliberately distinct
 * from [[OllamaEmbedHttpError]]: retrying the same oversized input always fails the same way, so callers mark the item
 * Failed-Systemic and move on — the production lesson inherited from data-ingestion's embedder. Upstream prevention is
 * the sub-splitter's `maxTokens` (D18).
 */
final case class EmbeddingContextLengthExceeded(detail: String, totalChars: Int)
    extends Exception(s"Ollama /api/embed rejected the input for context length ($totalChars chars total): $detail")
