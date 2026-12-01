/** Language-neutral process contract; providers receive one request on stdin. */
export interface BenchmarkCase {
  id: string;
  operation: string;
  datasetId: string;
  options: Record<string, unknown>;
  notes?: readonly string[];
  [metadata: string]: unknown;
}

export interface BenchmarkTimingOptions {
  warmup: number;
  samples: number;
  minSampleMs: number;
  maxBatchIterations: number;
}

export interface BenchmarkRequest extends BenchmarkTimingOptions {
  schemaVersion: 1;
  case: BenchmarkCase;
  datasetPath: string;
}

export interface BenchmarkSample {
  totalMs: number;
  iterations: number;
  msPerIteration: number;
}

export interface BenchmarkSummary {
  medianMs: number;
  p95Ms: number;
  minMs: number;
  maxMs: number;
  meanMs: number;
}

export interface BenchmarkProvider {
  id: string;
  version: string;
  runtime: string;
  [metadata: string]: unknown;
}

/** Numeric values without rounding; tokens preserve non-finite values and negative zero. */
export type BenchmarkValidationValue = number | "NaN" | "+Infinity" | "-Infinity" | "-0";

/** Canonical scientific columns from a fresh, seeded, untimed execution. */
export interface BenchmarkValidationOutput {
  schemaVersion: 1;
  fields: Record<string, readonly BenchmarkValidationValue[]>;
}

export interface BenchmarkResponse {
  schemaVersion: 1;
  provider: BenchmarkProvider;
  caseId: string;
  status: "ok" | "unsupported" | "error";
  setupMs?: number;
  warmupMs?: number;
  calibrationMs?: number;
  samples?: readonly BenchmarkSample[];
  summary?: BenchmarkSummary;
  output?: unknown;
  validationOutput?: BenchmarkValidationOutput;
  validationError?: string;
  error?: string;
  reason?: string;
  warnings?: readonly string[];
  notes?: readonly string[];
}
