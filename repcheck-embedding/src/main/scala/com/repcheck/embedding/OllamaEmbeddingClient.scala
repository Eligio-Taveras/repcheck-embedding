package com.repcheck.embedding

import cats.effect.Async
import cats.effect.std.UUIDGen
import cats.effect.syntax.temporal._
import cats.syntax.all._

import org.http4s.circe._
import org.http4s.client.Client
import org.http4s.{Method, Request}

import com.repcheck.utils.errors.{ErrorClassifier, NetworkAwareHttpClassifier, RetryWrapper}

/**
 * [[SemanticEmbeddingService]] over Ollama's batched `/api/embed` (one wire call per batch, `keep_alive` keeps the
 * model warm between batches). Transient failures (timeouts, refused connections, 429/5xx) retry via the shared
 * [[RetryWrapper]]; every reply is validated for exact count and dimension before anything is returned. The injected
 * `client` owns connection pooling and connect timeouts.
 */
final class OllamaEmbeddingClient[F[_]: Async: UUIDGen](client: Client[F], config: OllamaConfig, retry: RetryWrapper[F])
    extends SemanticEmbeddingService[F] {

  def embed(text: String): F[Array[Float]] =
    embedBatch(List(text)).flatMap(exactlyOne)

  /** `embedBatch` validates count == inputs, so a 1-text batch yields exactly 1 vector; guarded anyway, testably. */
  private[embedding] def exactlyOne(vectors: List[Array[Float]]): F[Array[Float]] =
    vectors match {
      case vector :: Nil => Async[F].pure(vector)
      case other =>
        Async[F].raiseError(
          OllamaEmbedResponseParseFailed(s"expected exactly 1 embedding, got ${other.size}", "single-embed reply")
        )
    }

  def embedBatch(texts: List[String]): F[List[Array[Float]]] =
    texts match {
      case Nil => Async[F].pure(Nil)
      case _ =>
        for {
          _             <- rejectEmptyInputs(texts)
          correlationId <- UUIDGen.randomUUID[F]
          embeddings <- retry.withRetry(
            postEmbed(texts),
            config.retry,
            OllamaEmbeddingClient.errorClassifier,
            OllamaEmbedRequestFailed.apply,
            correlationId,
          )
        } yield embeddings
    }

  /** Ollama 400s on empty input strings with an opaque body — fail loudly BEFORE the wire, naming the index. */
  private[embedding] def rejectEmptyInputs(texts: List[String]): F[Unit] =
    texts.zipWithIndex.collectFirst { case (text, index) if text.trim.isEmpty => index } match {
      case Some(index) => Async[F].raiseError(EmbeddingInputEmpty(index))
      case None        => Async[F].unit
    }

  private def postEmbed(texts: List[String]): F[List[Array[Float]]] = {
    val request = Request[F](Method.POST, OllamaEmbedWire.embedUri(config.baseUri))
      .withEntity(OllamaEmbedWire.requestJson(config, texts))
    client
      .run(request)
      .use { response =>
        response.bodyText.compile.string.flatMap { rawBody =>
          if (response.status.isSuccess) {
            OllamaEmbedWire
              .parseReply(rawBody)
              .flatMap(OllamaEmbedWire.validated(_, texts.size, config.expectedDimension))
              .liftTo[F]
          } else {
            Async[F].raiseError(OllamaEmbedWire.httpFailure(response.status.code, rawBody, texts))
          }
        }
      }
      .timeout(config.requestTimeout)
  }

}

object OllamaEmbeddingClient {

  private[embedding] val errorClassifier: ErrorClassifier =
    new NetworkAwareHttpClassifier({
      case OllamaEmbedHttpError(status, _) => Some(status)
      case _                               => None
    })

}
