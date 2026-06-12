package com.repcheck.embedding

/** Terminal wrapper raised by the retry layer: the `/api/embed` call failed systemically or exhausted its retries. */
final case class OllamaEmbedRequestFailed(detail: String, underlying: Throwable)
    extends Exception(s"Ollama /api/embed request failed: $detail", underlying)
