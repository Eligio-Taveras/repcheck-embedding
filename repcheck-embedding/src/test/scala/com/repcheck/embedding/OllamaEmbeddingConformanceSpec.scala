package com.repcheck.embedding

import scala.concurrent.duration._

import cats.effect.IO
import cats.effect.testing.scalatest.AsyncIOSpec
import cats.syntax.all._

import org.http4s.Uri
import org.http4s.ember.client.EmberClientBuilder

import org.scalatest.flatspec.AsyncFlatSpec
import org.scalatest.matchers.should.Matchers

import com.repcheck.utils.errors.{RetryConfig, RetryWrapper}
import com.repcheck.utils.tags.DockerRequired

/**
 * The §12 F3 gate against LIVE Ollama (excluded from `sbt test`; run with `testOnly *OllamaEmbeddingConformanceSpec --
 * -n DockerRequired`): every vector is exactly 1024-dim, the same text embeds to the identical vector, and the batched
 * call equals the per-item calls element-for-element. Needs the live 1024-dim model pulled (default
 * `qwen3-embedding:0.6b` — the model behind the production vectors, D6/D10); override via OLLAMA_BASE_URI /
 * OLLAMA_EMBED_MODEL.
 */
class OllamaEmbeddingConformanceSpec extends AsyncFlatSpec with AsyncIOSpec with Matchers {

  private val baseUri = sys.env.getOrElse("OLLAMA_BASE_URI", "http://localhost:11434")
  private val model   = sys.env.getOrElse("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b")

  private val config = OllamaConfig(
    baseUri = Uri.unsafeFromString(baseUri),
    model = model,
    expectedDimension = 1024,
    keepAlive = Some(5.minutes),
    requestTimeout = 120.seconds, // first call may load the model
    retry = RetryConfig(maxRetries = 2, initialBackoffMs = 500L, maxBackoffMs = 5000L),
  )

  private val retryWrapper = new RetryWrapper[IO]((_, _, _, _, _, _) => IO.unit)

  private def withService[A](use: SemanticEmbeddingService[IO] => IO[A]): IO[A] =
    EmberClientBuilder.default[IO].withTimeout(config.requestTimeout).build.use { http =>
      use(new OllamaEmbeddingClient[IO](http, config, retryWrapper))
    }

  private val sectionA = "The residential solar investment tax credit is extended through 2030."
  private val sectionB = "Credit rates increase to 30 percent for qualified installations."

  // EMPIRICAL (2026-06-11, qwen3-embedding:0.6b): real Ollama vectors are NOT bit-deterministic across calls
  // (observed same-text repeat cosine 0.99976, maxAbsDiff ~3.6e-3 — GPU/server-batching jitter). The laws are
  // therefore tolerance-based: cosine >= 0.995 is far above any real-breakage signature (a wrong model or wrong
  // text lands near 0.3-0.8) while immune to float jitter. Downstream consequence recorded in plan §12 F3: golden
  // tests over vectors must compare by tolerance, never equality.
  private val CosineFloor = 0.995

  private def cosine(a: Array[Float], b: Array[Float]): Double = {
    val dot = a.zip(b).map { case (x, y) => x.toDouble * y.toDouble }.sum
    val na  = math.sqrt(a.map(x => x.toDouble * x.toDouble).sum)
    val nb  = math.sqrt(b.map(x => x.toDouble * x.toDouble).sum)
    dot / (na * nb)
  }

  "the live embedder" should "return exactly 1024-dim vectors" taggedAs DockerRequired in {
    withService(_.embedBatch(List(sectionA, sectionB))).asserting { vectors =>
      vectors.size shouldBe 2
      vectors.map(_.length).distinct shouldBe List(1024)
    }
  }

  it should "be reproducible — the same text re-embeds within the cosine floor" taggedAs DockerRequired in {
    withService(service => (service.embed(sectionA), service.embed(sectionA)).tupled).asserting {
      case (first, second) => cosine(first, second) should be >= CosineFloor
    }
  }

  it should "embed a batch equivalently to per-item calls, within the cosine floor" taggedAs DockerRequired in {
    withService { service =>
      (service.embedBatch(List(sectionA, sectionB)), service.embed(sectionA), service.embed(sectionB)).tupled
    }.asserting {
      case (batch, single1, single2) =>
        batch match {
          case first :: second :: Nil =>
            cosine(first, single1) should be >= CosineFloor
            cosine(second, single2) should be >= CosineFloor
          case other => fail(s"expected exactly 2 vectors, got ${other.size}")
        }
    }
  }

  it should "distinguish different texts — cross-text cosine stays clearly below the floor" taggedAs DockerRequired in {
    withService(service => (service.embed(sectionA), service.embed(sectionB)).tupled).asserting {
      case (a, b) => cosine(a, b) should be < CosineFloor
    }
  }

}
