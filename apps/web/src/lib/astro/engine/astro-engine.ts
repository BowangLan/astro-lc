import type {
  AstroExecutionProvenance,
  AstroExecutionResult,
  AstroImplementation,
  AstroImplementationSelection,
  AstroOperation,
  AstroOperationHandlers,
  AstroOperationRequests,
  AstroOperationResults,
  AstroRunOptions,
} from "./astro-engine-types";

interface AstroImplementationState {
  implementation: AstroImplementation;
  initialized?: Promise<void>;
  tail: Promise<void>;
}

function checkAborted(signal?: AbortSignal) {
  if (signal?.aborted) throw new DOMException("Astronomy computation was cancelled.", "AbortError");
}

/**
 * Snapshot the contract's data-only result before another job can reuse runtime memory.
 * Typed-array slice() also materializes SharedArrayBuffer/WASM views into owned buffers.
 */
function snapshotResult<Value>(value: Value, copies = new Map<object, unknown>()): Value {
  if (value === null || typeof value !== "object") {
    if (typeof value === "function") throw new Error("Astronomy results must contain data only.");
    return value;
  }
  const previous = copies.get(value);
  if (previous !== undefined) return previous as Value;
  if (ArrayBuffer.isView(value)) {
    const copy =
      value instanceof DataView
        ? new DataView(
            new Uint8Array(value.buffer, value.byteOffset, value.byteLength).slice().buffer,
          )
        : (value as unknown as { slice(): unknown }).slice();
    copies.set(value, copy);
    return copy as Value;
  }
  if (value instanceof ArrayBuffer) {
    const copy = value.slice(0);
    copies.set(value, copy);
    return copy as Value;
  }
  if (Array.isArray(value)) {
    const copy: unknown[] = [];
    copies.set(value, copy);
    for (const item of value) copy.push(snapshotResult(item, copies));
    return copy as Value;
  }
  if (Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null) {
    throw new Error("Astronomy results must contain plain objects and numerical arrays.");
  }
  const copy: Record<string, unknown> = {};
  copies.set(value, copy);
  for (const [key, item] of Object.entries(value)) copy[key] = snapshotResult(item, copies);
  return copy as Value;
}

/**
 * Browser-local method dispatch. Different implementations can run independently;
 * jobs sharing one implementation are serialized, including initialization and result snapshots.
 * Cancellation suppresses queued jobs and late results. Synchronous kernels remain
 * non-preemptible unless the implementation explicitly cooperates with context.signal.
 */
export class AstroEngine {
  private states = new Map<string, AstroImplementationState>();
  private defaults: AstroImplementationSelection;
  private closing = false;
  private disposal: Promise<void> | null = null;

  constructor(
    implementations: readonly AstroImplementation[],
    selection: AstroImplementationSelection = {},
  ) {
    for (const implementation of implementations) {
      if (!implementation.id || !implementation.version) {
        throw new Error("Astronomy implementations require an ID and version.");
      }
      if (this.states.has(implementation.id)) {
        throw new Error(`Duplicate astronomy implementation: ${implementation.id}.`);
      }
      this.states.set(implementation.id, { implementation, tail: Promise.resolve() });
    }
    this.defaults = { ...selection };
    for (const [operation, implementationId] of Object.entries(this.defaults)) {
      this.resolve(operation as AstroOperation, implementationId);
    }
  }

  /** Registered support; does not initialize or download an implementation. */
  capabilities(): readonly AstroExecutionProvenance[] {
    return [...this.states.values()].flatMap(({ implementation }) =>
      (Object.keys(implementation.operations) as AstroOperation[])
        .filter((operation) => typeof implementation.operations[operation] === "function")
        .map((operation) => ({
          operation,
          implementationId: implementation.id,
          implementationVersion: implementation.version,
        })),
    );
  }

  supports(operation: AstroOperation, implementationId?: string): boolean {
    if (this.closing) return false;
    try {
      this.resolve(operation, implementationId);
      return true;
    } catch {
      return false;
    }
  }

  async run<Operation extends AstroOperation>(
    operation: Operation,
    request: AstroOperationRequests[Operation],
    options: AstroRunOptions = {},
  ): Promise<AstroExecutionResult<Operation>> {
    if (this.closing) throw new Error("The astronomy engine has been disposed.");
    checkAborted(options.signal);
    const state = this.resolve(operation, options.implementationId);
    const job = state.tail.then(async (): Promise<AstroExecutionResult<Operation>> => {
      if (this.closing) throw new Error("The astronomy engine has been disposed.");
      checkAborted(options.signal);
      state.initialized ??= Promise.resolve().then(() => state.implementation.initialize?.());
      await state.initialized;
      checkAborted(options.signal);
      const handler = state.implementation.operations[operation] as NonNullable<
        AstroOperationHandlers[Operation]
      >;
      const result = await handler(request, { signal: options.signal });
      checkAborted(options.signal);
      return {
        result: snapshotResult(result) as AstroOperationResults[Operation],
        provenance: {
          operation,
          implementationId: state.implementation.id,
          implementationVersion: state.implementation.version,
        },
      };
    });
    state.tail = job.then(
      () => undefined,
      () => undefined,
    );
    return job;
  }

  /** Stop accepting work, reject queued jobs, then release each initialized runtime once. */
  dispose(): Promise<void> {
    if (this.disposal) return this.disposal;
    this.closing = true;
    this.disposal = Promise.all(
      [...this.states.values()].map(async (state) => {
        await state.tail;
        if (state.initialized) await state.implementation.dispose?.();
      }),
    ).then(() => undefined);
    return this.disposal;
  }

  private resolve(operation: AstroOperation, implementationId?: string): AstroImplementationState {
    const selected = implementationId ?? this.defaults[operation];
    const state = selected
      ? this.states.get(selected)
      : [...this.states.values()].find(
          ({ implementation }) => typeof implementation.operations[operation] === "function",
        );
    if (!state || typeof state.implementation.operations[operation] !== "function") {
      throw new Error(
        selected
          ? `Astronomy implementation "${selected}" does not support "${operation}".`
          : `No astronomy implementation supports "${operation}".`,
      );
    }
    return state;
  }
}
