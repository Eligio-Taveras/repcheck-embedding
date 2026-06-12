package com.repcheck.embedding

/**
 * A returned vector's dimension differs from the configured one — the model behind the endpoint is not the expected
 * 1024-dim embedder (D6). Fails the call loudly; silently-wrong vectors would poison every downstream similarity.
 */
final case class EmbeddingDimensionMismatch(expectedDimension: Int, actualDimension: Int, index: Int)
    extends Exception(
      s"Ollama /api/embed vector at index $index has dimension $actualDimension, expected $expectedDimension"
    )
