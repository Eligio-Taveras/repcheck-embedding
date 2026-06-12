package com.repcheck.embedding

import scala.concurrent.duration._

import cats.effect.IO
import cats.effect.testing.scalatest.AsyncIOSpec
import cats.syntax.all._

import io.circe.parser.parse

import org.http4s.Uri
import org.http4s.ember.client.EmberClientBuilder

import com.github.tomakehurst.wiremock.WireMockServer
import com.github.tomakehurst.wiremock.client.WireMock._
import com.github.tomakehurst.wiremock.core.WireMockConfiguration
import com.github.tomakehurst.wiremock.stubbing.Scenario
import org.scalatest.flatspec.AsyncFlatSpec
import org.scalatest.matchers.should.Matchers
import org.scalatest.{BeforeAndAfterAll, BeforeAndAfterEach}

import com.repcheck.utils.errors.{RetryConfig, RetryWrapper}

/** Wire-protocol conformance against a simulated `/api/embed`; expectedDimension = 3 keeps fixtures readable. */
class OllamaEmbeddingClientSpec
    extends AsyncFlatSpec
    with AsyncIOSpec
    with Matchers
    with BeforeAndAfterAll
    with BeforeAndAfterEach {

  private val server = new WireMockServer(WireMockConfiguration.options().dynamicPort())

  override protected def beforeAll(): Unit = server.start()
  override protected def afterAll(): Unit  = server.stop()

  override protected def beforeEach(): Unit = {
    server.resetAll()
    ()
  }

  private val fastRetry = RetryConfig(maxRetries = 1, initialBackoffMs = 1L, maxBackoffMs = 5L)

  private def config(requestTimeout: FiniteDuration = 5.seconds): OllamaConfig =
    OllamaConfig(
      baseUri = Uri.unsafeFromString(server.baseUrl()),
      model = "test-embed",
      expectedDimension = 3,
      keepAlive = Some(60.seconds),
      requestTimeout = requestTimeout,
      retry = fastRetry,
    )

  private val retryWrapper = new RetryWrapper[IO]((_, _, _, _, _, _) => IO.unit)

  private def withClient[A](cfg: OllamaConfig)(use: OllamaEmbeddingClient[IO] => IO[A]): IO[A] =
    EmberClientBuilder.default[IO].build.use(http => use(new OllamaEmbeddingClient[IO](http, cfg, retryWrapper)))

  private def stubOk(body: String = """{"model":"test-embed","embeddings":[[1.0,2.0,3.0],[4.0,5.0,6.0]]}"""): Unit = {
    server.stubFor(post(urlEqualTo("/api/embed")).willReturn(okJson(body)))
    ()
  }

  private def countRequests(): Int =
    server.findAll(postRequestedFor(urlEqualTo("/api/embed"))).size()

  "embedBatch" should "return the decoded vectors and send the documented request shape" in {
    stubOk()
    withClient(config())(_.embedBatch(List("a", "b"))).asserting { vectors =>
      vectors.map(_.toList) shouldBe List(List(1.0f, 2.0f, 3.0f), List(4.0f, 5.0f, 6.0f))
      val body = parse(server.findAll(postRequestedFor(urlEqualTo("/api/embed"))).get(0).getBodyAsString)
        .fold(e => fail(s"request was not JSON: $e"), identity)
      body.hcursor.get[String]("model") shouldBe Right("test-embed")
      body.hcursor.get[List[String]]("input") shouldBe Right(List("a", "b"))
      body.hcursor.get[String]("keep_alive") shouldBe Right("60s")
    }
  }

  it should "short-circuit an empty batch without a wire call" in {
    withClient(config())(_.embedBatch(Nil)).asserting { vectors =>
      vectors shouldBe Nil
      countRequests() shouldBe 0
    }
  }

  it should "reject an empty or whitespace-only input BEFORE the wire call, naming its index" in {
    withClient(config())(_.embedBatch(List("a", "   ", "c"))).attempt.asserting {
      case Left(EmbeddingInputEmpty(index)) =>
        index shouldBe 1
        countRequests() shouldBe 0 // never reached Ollama
      case other => fail(s"expected EmbeddingInputEmpty, got $other")
    }
  }

  it should "surface a context-length 400 as the typed poison-input error without retrying" in {
    server.stubFor(
      post(urlEqualTo("/api/embed"))
        .willReturn(aResponse().withStatus(400).withBody("""{"error":"exceeds maximum context length"}"""))
    )
    withClient(config())(_.embedBatch(List("a"))).attempt.asserting {
      case Left(e: OllamaEmbedRequestFailed) =>
        e.underlying shouldBe a[EmbeddingContextLengthExceeded]
        countRequests() shouldBe 1 // systemic: no retry on a poison input
      case other => fail(s"expected OllamaEmbedRequestFailed, got $other")
    }
  }

  it should "reject a count mismatch as systemic" in {
    stubOk() // 2 vectors for 3 inputs
    withClient(config())(_.embedBatch(List("a", "b", "c"))).attempt.asserting {
      case Left(e: OllamaEmbedRequestFailed) =>
        e.underlying shouldBe EmbeddingCountMismatch(3, 2)
        countRequests() shouldBe 1
      case other => fail(s"expected OllamaEmbedRequestFailed, got $other")
    }
  }

  it should "reject a dimension mismatch as systemic" in {
    stubOk("""{"model":"test-embed","embeddings":[[1.0,2.0,3.0],[4.0,5.0]]}""")
    withClient(config())(_.embedBatch(List("a", "b"))).attempt.asserting {
      case Left(e: OllamaEmbedRequestFailed) =>
        e.underlying shouldBe EmbeddingDimensionMismatch(3, 2, 1)
        countRequests() shouldBe 1
      case other => fail(s"expected OllamaEmbedRequestFailed, got $other")
    }
  }

  it should "retry a transient 5xx and succeed" in {
    server.stubFor(
      post(urlEqualTo("/api/embed"))
        .inScenario("recovery")
        .whenScenarioStateIs(Scenario.STARTED)
        .willReturn(aResponse().withStatus(503).withBody("busy"))
        .willSetStateTo("recovered")
    )
    server.stubFor(
      post(urlEqualTo("/api/embed"))
        .inScenario("recovery")
        .whenScenarioStateIs("recovered")
        .willReturn(okJson("""{"model":"test-embed","embeddings":[[1.0,2.0,3.0]]}"""))
    )
    withClient(config())(_.embedBatch(List("a"))).asserting { vectors =>
      vectors.map(_.toList) shouldBe List(List(1.0f, 2.0f, 3.0f))
      countRequests() shouldBe 2
    }
  }

  it should "fail fast on a systemic 4xx without retrying" in {
    server.stubFor(post(urlEqualTo("/api/embed")).willReturn(aResponse().withStatus(400).withBody("bad request")))
    withClient(config())(_.embedBatch(List("a"))).attempt.asserting {
      case Left(e: OllamaEmbedRequestFailed) =>
        e.underlying shouldBe OllamaEmbedHttpError(400, "bad request")
        countRequests() shouldBe 1
      case other => fail(s"expected OllamaEmbedRequestFailed, got $other")
    }
  }

  it should "treat an unparseable 200 body as systemic" in {
    server.stubFor(post(urlEqualTo("/api/embed")).willReturn(okJson("""{"model":"m"}""")))
    withClient(config())(_.embedBatch(List("a"))).attempt.asserting {
      case Left(e: OllamaEmbedRequestFailed) =>
        e.underlying shouldBe a[OllamaEmbedResponseParseFailed]
        countRequests() shouldBe 1
      case other => fail(s"expected OllamaEmbedRequestFailed, got $other")
    }
  }

  it should "retry a timed-out call as transient, then fail wrapped once retries are spent" in {
    server.stubFor(
      post(urlEqualTo("/api/embed"))
        .willReturn(okJson("""{"model":"m","embeddings":[[1.0,2.0,3.0]]}""").withFixedDelay(800))
    )
    withClient(config(requestTimeout = 150.millis))(_.embedBatch(List("a"))).attempt.asserting {
      case Left(e: OllamaEmbedRequestFailed) =>
        e.underlying shouldBe a[java.util.concurrent.TimeoutException]
        countRequests() shouldBe 2 // first attempt + one retry
      case other => fail(s"expected OllamaEmbedRequestFailed, got $other")
    }
  }

  "embed" should "return the single vector" in {
    stubOk("""{"model":"test-embed","embeddings":[[7.0,8.0,9.0]]}""")
    withClient(config())(_.embed("a")).asserting(_.toList shouldBe List(7.0f, 8.0f, 9.0f))
  }

  "exactlyOne" should "guard the impossible non-single shapes, testably" in {
    withClient(config()) { client =>
      (client.exactlyOne(Nil).attempt, client.exactlyOne(List(Array(1.0f), Array(2.0f))).attempt).tupled
    }.asserting {
      case (Left(none: OllamaEmbedResponseParseFailed), Left(two: OllamaEmbedResponseParseFailed)) =>
        none.detail should include("got 0")
        two.detail should include("got 2")
      case other => fail(s"expected two parse failures, got $other")
    }
  }

}
