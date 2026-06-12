package com.repcheck.embedding

import io.circe.Json
import io.circe.parser.parse
import io.circe.syntax._

import org.http4s.Uri

/** Pure request/response mapping for `/api/embed` — kept side-effect free so every wire branch is directly testable. */
private[embedding] object OllamaEmbedWire {

  def embedUri(baseUri: Uri): Uri = baseUri / "api" / "embed"

  def requestJson(config: OllamaConfig, texts: List[String]): Json = {
    val base = Json.obj(
      "model"      -> config.model.asJson,
      "input"      -> Json.fromValues(texts.map(_.asJson)),
      "dimensions" -> config.expectedDimension.asJson,
    )
    config.keepAlive.fold(base)(duration => base.deepMerge(Json.obj("keep_alive" -> s"${duration.toSeconds}s".asJson)))
  }

  /**
   * Classify a non-2xx reply: a 400 whose body names "context length" is the typed poison-input error — retrying the
   * same oversized input always fails the same way, so callers mark it Failed-Systemic (the data-ingestion lesson).
   */
  def httpFailure(status: Int, rawBody: String, texts: List[String]): Exception =
    if (status == 400 && rawBody.toLowerCase.contains("context length")) {
      EmbeddingContextLengthExceeded(rawBody.trim, texts.map(_.length).sum)
    } else {
      OllamaEmbedHttpError(status, rawBody)
    }

  def parseReply(rawBody: String): Either[OllamaEmbedResponseParseFailed, List[Array[Float]]] =
    for {
      body <- parse(rawBody).left.map(e => OllamaEmbedResponseParseFailed(e.message, rawBody))
      embeddings <- body.hcursor
        .get[List[List[Float]]]("embeddings")
        .left
        .map(_ => OllamaEmbedResponseParseFailed("no 'embeddings' array of float vectors", rawBody))
    } yield embeddings.map(_.toArray)

  /** The two silent-corruption guards: positional pairing needs exact counts, similarity needs the exact dimension. */
  def validated(
    embeddings: List[Array[Float]],
    expectedCount: Int,
    expectedDimension: Int,
  ): Either[Exception, List[Array[Float]]] =
    if (embeddings.sizeIs != expectedCount) {
      Left(EmbeddingCountMismatch(expectedCount, embeddings.size))
    } else {
      embeddings.zipWithIndex
        .collectFirst {
          case (vector, index) if vector.length != expectedDimension =>
            EmbeddingDimensionMismatch(expectedDimension, vector.length, index)
        }
        .toLeft(embeddings)
    }

}
