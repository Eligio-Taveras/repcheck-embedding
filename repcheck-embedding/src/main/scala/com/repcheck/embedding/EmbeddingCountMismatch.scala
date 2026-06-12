package com.repcheck.embedding

/** The reply carried a different number of vectors than texts sent — positional pairing would be silently wrong. */
final case class EmbeddingCountMismatch(expectedCount: Int, actualCount: Int)
    extends Exception(s"Ollama /api/embed returned $actualCount embeddings for $expectedCount inputs")
