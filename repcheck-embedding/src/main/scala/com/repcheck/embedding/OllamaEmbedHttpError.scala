package com.repcheck.embedding

/** A non-2xx reply from `/api/embed`. The status code drives retry classification (429/5xx are transient). */
final case class OllamaEmbedHttpError(status: Int, body: String)
    extends Exception(s"Ollama /api/embed returned HTTP $status: $body")
