import { queryOptions } from "@tanstack/react-query";
import type { DownloadRequest, SearchMethod, SearchProduct } from "./api";

export interface DownloadHistoryEntry {
  id: string;
  filename: string;
  downloadedAt: number;
  product: SearchProduct;
  method: SearchMethod;
  cutoutSize?: [height: number, width: number];
}

export function cutoutDimensions(request: DownloadRequest): [number, number] | undefined {
  if (request.method !== "tesscut") return undefined;
  const size = request.cutout_size ?? 5;
  return typeof size === "number" ? [size, size] : size;
}

export function downloadHistoryId(request: DownloadRequest) {
  const size = cutoutDimensions(request);
  const id = `${request.method}:${request.download_id}`;
  return size ? `${id}:${size.join("x")}` : id;
}

function openDatabase() {
  return new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open("astro-lc-downloads", 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("entries", { keyPath: "id" });
      request.result.createObjectStore("files");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function transact<T>(
  stores: string[],
  mode: IDBTransactionMode,
  run: (transaction: IDBTransaction) => IDBRequest<T>,
): Promise<T> {
  const database = await openDatabase();
  try {
    return await new Promise<T>((resolve, reject) => {
      const transaction = database.transaction(stores, mode);
      transaction.oncomplete = () => resolve(request.result);
      transaction.onabort = () =>
        reject(transaction.error ?? new Error("Download storage was interrupted."));
      let request: IDBRequest<T>;
      try {
        request = run(transaction);
      } catch (error) {
        transaction.abort();
        reject(error);
      }
    });
  } finally {
    database.close();
  }
}

async function listDownloads() {
  // Keep metadata separate so rendering history never reads the FITS blobs.
  const entries: DownloadHistoryEntry[] = await transact(["entries"], "readonly", (transaction) =>
    transaction.objectStore("entries").getAll(),
  );
  return entries.sort((a, b) => b.downloadedAt - a.downloadedAt);
}

export const downloadHistoryOptions = queryOptions({
  queryKey: ["download-history"],
  queryFn: listDownloads,
  networkMode: "always",
  retry: false,
});

export async function getSavedDownload(id: string): Promise<File | undefined> {
  return transact(["files"], "readonly", (transaction) => transaction.objectStore("files").get(id));
}

export async function rememberDownload(
  request: DownloadRequest,
  product: SearchProduct,
  file: File,
) {
  const entry: DownloadHistoryEntry = {
    id: downloadHistoryId(request),
    filename: file.name,
    downloadedAt: Date.now(),
    product,
    method: request.method,
    cutoutSize: cutoutDimensions(request),
  };

  await transact(["entries", "files"], "readwrite", (transaction) => {
    transaction.objectStore("files").put(file, entry.id);
    return transaction.objectStore("entries").put(entry);
  });
}

export async function removeSavedDownload(id: string) {
  await transact(["entries", "files"], "readwrite", (transaction) => {
    transaction.objectStore("files").delete(id);
    return transaction.objectStore("entries").delete(id);
  });
}
