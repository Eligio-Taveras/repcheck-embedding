package com.repcheck.embedding

import scala.concurrent.duration._

import org.http4s.Uri

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

import com.repcheck.utils.errors.RetryConfig

/** Equivalence-class coverage of the pure wire mapping and the two silent-corruption guards. */
class OllamaEmbedWireSpec extends AnyFlatSpec with Matchers {

  private val config = OllamaConfig(
    baseUri = Uri.unsafeFromString("http://localhost:11434"),
    model = "qwen3-embedding:0.6b",
    expectedDimension = 3,
    keepAlive = 300.seconds,
    requestTimeout = 30.seconds,
    retry = RetryConfig(),
  )

  "embedUri" should "append /api/embed to the base" in {
    OllamaEmbedWire.embedUri(config.baseUri).renderString shouldBe "http://localhost:11434/api/embed"
  }

  "requestJson" should "carry model, the input array, and keep_alive in seconds" in {
    val cursor = OllamaEmbedWire.requestJson(config, List("a", "b")).hcursor
    cursor.get[String]("model") shouldBe Right("qwen3-embedding:0.6b")
    cursor.get[List[String]]("input") shouldBe Right(List("a", "b"))
    cursor.get[String]("keep_alive") shouldBe Right("300s")
  }

  "parseReply" should "decode the embeddings matrix" in {
    OllamaEmbedWire.parseReply("""{"model":"m","embeddings":[[1.0,2.0,3.0],[4.0,5.0,6.0]]}""") match {
      case Right(vectors) => vectors.map(_.toList) shouldBe List(List(1.0f, 2.0f, 3.0f), List(4.0f, 5.0f, 6.0f))
      case Left(err)      => fail(s"expected parsed vectors, got $err")
    }
  }

  it should "fail on a body that is not JSON" in {
    OllamaEmbedWire.parseReply("nope") match {
      case Left(err) => err.rawBody shouldBe "nope"
      case Right(v)  => fail(s"expected a parse failure, got $v")
    }
  }

  it should "fail on a reply with no embeddings array" in {
    OllamaEmbedWire.parseReply("""{"model":"m"}""") match {
      case Left(err) => err.detail should include("embeddings")
      case Right(v)  => fail(s"expected a parse failure, got $v")
    }
  }

  "validated" should "pass exact count and dimension through unchanged" in {
    val vectors = List(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f))
    OllamaEmbedWire.validated(vectors, expectedCount = 2, expectedDimension = 3) shouldBe Right(vectors)
  }

  it should "reject a count mismatch" in {
    OllamaEmbedWire.validated(List(Array(1.0f)), expectedCount = 2, expectedDimension = 1) match {
      case Left(EmbeddingCountMismatch(expected, actual)) =>
        expected shouldBe 2
        actual shouldBe 1
      case other => fail(s"expected EmbeddingCountMismatch, got $other")
    }
  }

  it should "reject a dimension mismatch, naming the offending index" in {
    val vectors = List(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f))
    OllamaEmbedWire.validated(vectors, expectedCount = 2, expectedDimension = 3) match {
      case Left(EmbeddingDimensionMismatch(expected, actual, index)) =>
        expected shouldBe 3
        actual shouldBe 2
        index shouldBe 1
      case other => fail(s"expected EmbeddingDimensionMismatch, got $other")
    }
  }

}
