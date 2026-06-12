package com.repcheck.embedding

import scala.concurrent.duration.FiniteDuration

import org.http4s.Uri

import pureconfig.ConfigReader

import com.repcheck.utils.errors.RetryConfig
import com.repcheck.utils.http4s.Http4sConfigReaders.given

/**
 * Embedding-side Ollama knobs (§7c — every throughput knob is config, not code). Client parallelism (`parEvalMap`
 * widths matched to OLLAMA_NUM_PARALLEL) is the CALLING pipeline's concern; this library exposes the batched call.
 * Connect timeout is owned by whoever builds the injected http4s `Client`.
 *
 * @param keepAlive
 *   sent on every request so the embedding model stays loaded between batches — no cold reloads mid-backfill
 * @param expectedDimension
 *   every returned vector must have exactly this many components (D6: 1024) or the call fails loudly
 */
final case class OllamaConfig(
  baseUri: Uri,
  model: String,
  expectedDimension: Int,
  keepAlive: FiniteDuration,
  requestTimeout: FiniteDuration,
  retry: RetryConfig,
) derives ConfigReader
