package com.repcheck.embedding

/**
 * 1024-dim semantic embeddings (D6: one model everywhere; D10: served by Ollama). Vectors are `Array[Float]` today —
 * repo-consistent with every embedding DO; the type-safe `Vector1024` is a deferred one-shot conversion (decision A).
 * Dimension is validated on every reply, so a misconfigured model fails loudly, never with silently-wrong vectors.
 */
trait SemanticEmbeddingService[F[_]] {

  def embed(text: String): F[Array[Float]]

  /** ONE wire call per batch (§7c — the batched `/api/embed` array form is the embedding-throughput lever). */
  def embedBatch(texts: List[String]): F[List[Array[Float]]]

}
