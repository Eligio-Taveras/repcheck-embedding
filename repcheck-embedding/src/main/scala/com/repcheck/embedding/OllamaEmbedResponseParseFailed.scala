package com.repcheck.embedding

/** A 2xx reply whose body is not the expected `/api/embed` shape (bad JSON or a missing `embeddings` array). */
final case class OllamaEmbedResponseParseFailed(detail: String, rawBody: String)
    extends Exception(s"Ollama /api/embed response could not be parsed: $detail; body: $rawBody")
