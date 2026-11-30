import { expect, test } from "bun:test";
import type { FitsObservation } from "../src/features/studio/model/fits";
import { PldApertureStore } from "../src/features/studio/state/pld-aperture-store";
import type { PldWorker } from "../src/features/studio/state/pld-aperture-store";
import { apertureKey } from "../src/features/studio/workers/pld-worker-protocol";
import type {
  PldWorkerRequest,
  PldWorkerResponse,
} from "../src/features/studio/workers/pld-worker-protocol";

class WorkerStub implements PldWorker {
  onmessage: PldWorker["onmessage"] = null;
  onerror: PldWorker["onerror"] = null;
  messages: PldWorkerRequest[] = [];
  terminated = false;
  postMessage(message: PldWorkerRequest) {
    this.messages.push(message);
  }
  terminate() {
    this.terminated = true;
  }
  result(flux: Float64Array) {
    const request = this.messages.at(-1);
    if (request?.type !== "extract") throw new Error("No active extraction.");
    const data: PldWorkerResponse = {
      type: "result",
      id: request.id,
      key: request.key,
      flux,
    };
    this.onmessage?.({ data } as MessageEvent<PldWorkerResponse>);
  }
}

const observation: FitsObservation = {
  target: "Target",
  time: Float64Array.of(1, 2),
  timeLabel: "days",
  quality: null,
  aperture: null,
  pixelFrames: null,
  series: [{ name: "PLD Flux", unit: "e-/s", flux: Float64Array.of(10, 11) }],
};

test("canonical apertures reuse PLD results and clone observation input only once", () => {
  const worker = new WorkerStub();
  const store = new PldApertureStore(observation, () => worker);
  expect(apertureKey([2, 0, 2])).toBe("0,2");
  store.request([[2, 0, 2]]);
  expect(worker.messages.map(({ type }) => type)).toEqual(["initialize", "extract"]);
  const initialization = worker.messages[0];
  expect(initialization.type).toBe("initialize");
  if (initialization.type === "initialize") {
    expect(initialization.observation.time).toBe(observation.time);
    expect(initialization.observation.series).toEqual([]);
  }
  const flux = Float64Array.of(9, 10);
  worker.result(flux);
  store.request([[0, 2]]);
  expect(worker.messages).toHaveLength(2);
  expect(store.getSnapshot().get("0,2")).toEqual({ status: "ready", flux });
  expect(observation.series[0].flux).toEqual(Float64Array.of(10, 11));
  store.close();
});

test("obsolete preview results and queued previews never replace the current aperture", () => {
  const worker = new WorkerStub();
  const store = new PldApertureStore(observation, () => worker);
  store.request([[0], [3]]);
  store.request([[1], [3]]);
  store.request([[2], [3]]);
  worker.result(Float64Array.of(100, 100));
  expect(store.getSnapshot().has("0")).toBe(false);
  expect(store.getSnapshot().has("1")).toBe(false);
  const requests = worker.messages.filter((message) => message.type === "extract");
  expect(requests.map(({ key }) => key)).toEqual(["0", "2"]);
  worker.result(Float64Array.of(20, 21));
  expect(store.getSnapshot().get("2")?.status).toBe("ready");
  expect(worker.messages.at(-1)).toMatchObject({ type: "extract", key: "3" });
  store.close();
});

test("worker failures surface an unavailable result with no raw-sum fallback", () => {
  const worker = new WorkerStub();
  const store = new PldApertureStore(observation, () => worker);
  store.request([[0], [1]]);
  worker.onerror?.({} as ErrorEvent);
  expect(worker.terminated).toBe(true);
  expect(store.getSnapshot().get("0")).toEqual({
    status: "unavailable",
    message: "The browser could not finish PLD correction.",
  });
  expect(store.getSnapshot().get("1")?.status).toBe("unavailable");
});

test("reconnecting a closed store restarts unfinished requests and ignores its old worker", () => {
  const workers: WorkerStub[] = [];
  const store = new PldApertureStore(observation, () => {
    const worker = new WorkerStub();
    workers.push(worker);
    return worker;
  });
  store.request([[0]]);
  store.close();
  store.request([[1]]);
  workers[0].result(Float64Array.of(100, 100));
  workers[0].onerror?.({} as ErrorEvent);
  expect(store.getSnapshot().get("1")?.status).toBe("pending");
  workers[1].result(Float64Array.of(10, 11));
  expect(store.getSnapshot().get("1")?.status).toBe("ready");
  store.close();
});
