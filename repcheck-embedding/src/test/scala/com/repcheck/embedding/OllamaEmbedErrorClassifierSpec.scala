package com.repcheck.embedding

import java.net.ConnectException
import java.util.concurrent.TimeoutException

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

import com.repcheck.utils.errors.ErrorClass

class OllamaEmbedErrorClassifierSpec extends AnyFlatSpec with Matchers {

  private val classifier = OllamaEmbeddingClient.errorClassifier

  "the classifier" should "treat 429 and 5xx replies as transient" in {
    List(429, 500, 502, 503, 504).foreach { status =>
      classifier.classify(OllamaEmbedHttpError(status, "")) shouldBe ErrorClass.Transient
    }
  }

  it should "treat other HTTP statuses as systemic" in {
    List(400, 404, 422).foreach { status =>
      classifier.classify(OllamaEmbedHttpError(status, "")) shouldBe ErrorClass.Systemic
    }
  }

  it should "treat timeouts and refused connections as transient" in {
    classifier.classify(new TimeoutException("slow")) shouldBe ErrorClass.Transient
    classifier.classify(new ConnectException("refused")) shouldBe ErrorClass.Transient
  }

  it should "treat validation, parse, and poison-input failures as systemic" in {
    classifier.classify(EmbeddingDimensionMismatch(1024, 768, 0)) shouldBe ErrorClass.Systemic
    classifier.classify(OllamaEmbedResponseParseFailed("d", "b")) shouldBe ErrorClass.Systemic
    classifier.classify(EmbeddingContextLengthExceeded("too long", 99)) shouldBe ErrorClass.Systemic
    classifier.classify(EmbeddingInputEmpty(0)) shouldBe ErrorClass.Systemic
  }

}
