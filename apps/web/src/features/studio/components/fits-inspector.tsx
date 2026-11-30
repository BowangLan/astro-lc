import { ChevronLeft, ChevronRight, FileText } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  bytePageSize,
  columnPageSize,
  headerPageSize,
  rowPageSize,
  vectorPageSize,
} from "../model/fits-inspection";
import type {
  FitsManifest,
  FitsPreview,
  HduSummary,
  InspectorRequest,
  InspectorResponse,
  PreviewRequest,
} from "../model/fits-inspection";

const number = new Intl.NumberFormat();
const firstPreview: PreviewRequest = {
  hdu: 0,
  view: "header",
  page: 0,
  columnPage: 0,
  vectorPage: 0,
};
const cellClass = "border-b px-2 py-1.5 text-left whitespace-nowrap";

export function FitsInspector({ file }: { file: File }) {
  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button type="button" variant="ghost" size="sm" title="Inspect FITS">
          <FileText aria-hidden="true" />
          <span className="sr-only sm:not-sr-only">Inspect FITS</span>
        </Button>
      </DialogTrigger>
      <DialogContent className="flex h-[min(46rem,calc(100dvh-2rem))] min-w-0 flex-col gap-3 sm:max-w-5xl">
        <header className="min-w-0 shrink-0 space-y-1 pr-8">
          <DialogTitle>FITS Inspector</DialogTitle>
          <DialogDescription className="truncate font-mono text-xs" title={file.name}>
            {file.name}
          </DialogDescription>
        </header>
        <InspectorContents file={file} />
      </DialogContent>
    </Dialog>
  );
}

type PreviewResponse = Extract<InspectorResponse, { type: "preview" | "preview-error" }>;

function InspectorContents({ file }: { file: File }) {
  const worker = useRef<Worker | null>(null);
  const [manifest, setManifest] = useState<FitsManifest | null>(null);
  const [openError, setOpenError] = useState<string | null>(null);
  const [request, setRequest] = useState(firstPreview);
  const [response, setResponse] = useState<PreviewResponse | null>(null);
  const requestKey = JSON.stringify(request);

  useEffect(() => {
    const instance = new Worker(new URL("../workers/fits-inspector.worker.ts", import.meta.url), {
      type: "module",
    });
    worker.current = instance;
    instance.onmessage = ({ data }: MessageEvent<InspectorResponse>) => {
      if (data.type === "manifest") setManifest(data.manifest);
      else if (data.type === "open-error") setOpenError(data.message);
      else setResponse(data);
    };
    instance.onerror = () => setOpenError("The browser could not open the FITS inspector.");
    instance.postMessage({ type: "open", file } satisfies InspectorRequest);
    return () => {
      instance.terminate();
      worker.current = null;
    };
  }, [file]);

  useEffect(() => {
    if (!manifest) return;
    worker.current?.postMessage({
      type: "preview",
      key: requestKey,
      request,
    } satisfies InspectorRequest);
  }, [manifest, request, requestKey]);

  if (openError)
    return (
      <p role="alert" className="text-sm text-destructive">
        {openError}
      </p>
    );
  if (!manifest) return <LoadingPreview label="Reading HDUs…" />;

  const hdu = manifest.hdus[request.hdu];
  const current = response?.key === requestKey ? response : null;
  const preview = current?.type === "preview" ? current.preview : null;
  const paging =
    response?.type === "preview" &&
    response.request.hdu === request.hdu &&
    response.request.view === request.view
      ? response.preview
      : null;
  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2">
        <label className="flex min-w-0 items-center gap-2 text-xs font-medium">
          HDU
          <select
            className="h-8 min-w-0 max-w-full rounded-md border bg-background px-2 text-sm"
            value={request.hdu}
            onChange={(event) =>
              setRequest({ ...firstPreview, hdu: Number(event.target.value), view: request.view })
            }
          >
            {manifest.hdus.map(({ index, name }) => (
              <option key={index} value={index}>
                {index} · {name}
              </option>
            ))}
          </select>
        </label>
        <div className="flex max-w-full flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span>{hdu.format}</span>
          {hdu.axes.length ? (
            <span className="min-w-0 wrap-anywhere">Axes {hdu.axes.join(" × ")}</span>
          ) : null}
          <span>BITPIX {hdu.bitpix}</span>
          <span>{number.format(hdu.dataLength)} data bytes</span>
          {request.view === "bytes" ? (
            <span>Data offset {number.format(hdu.dataOffset)}</span>
          ) : null}
        </div>
      </div>

      <Tabs
        value={request.view}
        activationMode="manual"
        onValueChange={(view) =>
          setRequest({ ...firstPreview, hdu: request.hdu, view: view as PreviewRequest["view"] })
        }
        className="min-h-0 flex-1 gap-2"
      >
        <div className="shrink-0 border-b">
          <TabsList variant="line" aria-label="FITS inspection view">
            <TabsTrigger value="header">Header</TabsTrigger>
            <TabsTrigger value="data">Data</TabsTrigger>
            <TabsTrigger value="bytes">Bytes</TabsTrigger>
          </TabsList>
        </div>
        <TabsContent value={request.view} className="flex min-h-0 min-w-0 flex-col">
          {current?.type === "preview-error" ? (
            <p role="alert" className="p-2 text-sm text-destructive">
              {current.message}
            </p>
          ) : preview ? (
            <div
              key={requestKey}
              className="min-h-0 min-w-0 flex-1 overflow-auto rounded-md border bg-background"
            >
              <PreviewContents preview={preview} request={request} />
            </div>
          ) : (
            <LoadingPreview label="Reading FITS data…" />
          )}
        </TabsContent>
      </Tabs>

      <InspectorFooter
        manifest={manifest}
        hdu={hdu}
        request={request}
        paging={paging}
        setRequest={setRequest}
      />
    </>
  );
}

function InspectorFooter({
  manifest,
  hdu,
  request,
  paging,
  setRequest,
}: {
  manifest: FitsManifest;
  hdu: HduSummary;
  request: PreviewRequest;
  paging: FitsPreview | null;
  setRequest: (request: PreviewRequest) => void;
}) {
  const pagers = previewPagers(paging, hdu.headerOffset);

  return (
    <footer className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted-foreground">
      <span>
        {manifest.hdus.length} {manifest.hdus.length === 1 ? "HDU" : "HDUs"}
        {manifest.gzip ? ` · ${number.format(manifest.byteLength)} bytes after gzip decoding` : ""}
      </span>
      <div className="ml-auto flex min-w-0 flex-wrap items-center gap-2">
        {pagers.map(({ axis, ...pager }) => (
          <Pager
            key={axis}
            {...pager}
            page={request[axis]}
            onChange={(page) => setRequest({ ...request, vectorPage: 0, [axis]: page })}
          />
        ))}
      </div>
    </footer>
  );
}

function previewPagers(preview: FitsPreview | null, headerOffset: number) {
  if (!preview || preview.kind === "empty") return [];
  const pagers: {
    axis: "page" | "columnPage" | "vectorPage";
    label: string;
    total: number;
    pageSize: number;
    origin?: number;
  }[] = [];
  if (preview.kind === "table") {
    if (preview.columnCount > columnPageSize) {
      pagers.push({
        axis: "columnPage",
        label: "Column",
        total: preview.columnCount,
        pageSize: columnPageSize,
      });
    }
    const length = preview.rows.reduce(
      (largest, row) => Math.max(largest, ...row.map(({ length }) => length)),
      0,
    );
    if (length > vectorPageSize) {
      pagers.push({
        axis: "vectorPage",
        label: "Element",
        total: length,
        pageSize: vectorPageSize,
      });
    }
  }
  const total = preview.total;
  switch (preview.kind) {
    case "header":
      pagers.push({ axis: "page", label: "Card", total, pageSize: headerPageSize });
      break;
    case "bytes":
      pagers.push({
        axis: "page",
        label: "Byte",
        total,
        pageSize: bytePageSize,
        origin: headerOffset,
      });
      break;
    case "table":
      pagers.push({ axis: "page", label: "Row", total, pageSize: rowPageSize });
      break;
    case "image":
      pagers.push({
        axis: "page",
        label: preview.randomGroups ? "Value" : "Pixel",
        total,
        pageSize: rowPageSize,
      });
      break;
  }
  return pagers;
}

function LoadingPreview({ label }: { label: string }) {
  return (
    <p
      role="status"
      className="flex flex-1 items-center justify-center gap-2 text-xs text-muted-foreground"
    >
      <Spinner aria-hidden="true" />
      {label}
    </p>
  );
}

function PreviewContents({ preview, request }: { preview: FitsPreview; request: PreviewRequest }) {
  switch (preview.kind) {
    case "empty":
      return <p className="p-3 text-sm text-muted-foreground">{preview.message}</p>;
    case "header":
      return (
        <pre
          aria-label="Raw FITS header cards"
          className="w-max p-3 font-mono text-xs leading-relaxed"
        >
          {preview.cards.map((card, line) => (
            <span className="block" key={request.page * headerPageSize + line}>
              <span aria-hidden="true" className="mr-3 inline-block text-muted-foreground">
                {String(request.page * headerPageSize + line + 1).padStart(4)}
              </span>
              {card}
            </span>
          ))}
        </pre>
      );
    case "bytes":
      return (
        <pre
          aria-label="Raw FITS bytes in hexadecimal"
          className="w-max p-3 font-mono text-xs leading-relaxed"
        >
          {hexDump(preview.bytes, preview.offset)}
        </pre>
      );
    case "image":
      return (
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-muted text-muted-foreground">
            <tr>
              <th scope="col" className={cellClass}>
                {preview.randomGroups ? "Group / Coordinate" : "Pixel Coordinates"}
              </th>
              <th scope="col" className={cellClass}>
                Stored value
              </th>
              <th scope="col" className={cellClass}>
                Scaled value
              </th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {preview.values.map(({ location, raw, scaled }, index) => (
              <tr key={request.page * rowPageSize + index}>
                <th scope="row" className={cellClass}>
                  {location}
                </th>
                <td className={cellClass}>{raw}</td>
                <td className={cellClass}>{scaled}</td>
              </tr>
            ))}
          </tbody>
        </table>
      );
    case "table":
      return (
        <table className="w-full text-xs">
          <caption className="px-2 py-1.5 text-left text-muted-foreground">
            {preview.tileCompressed ? "Stored Compressed Tiles" : "Stored Table Values"}
          </caption>
          <thead className="sticky top-0 bg-muted text-muted-foreground">
            <tr>
              <th scope="col" className={cellClass}>
                Row
              </th>
              {preview.columns.map((column) => (
                <th scope="col" key={column.index} className={cellClass}>
                  {column.name}
                  <span className="block font-mono font-normal">
                    {[column.format, column.unit, column.dimensions].filter(Boolean).join(" · ")}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {preview.rows.map((row, rowIndex) => (
              <tr key={request.page * rowPageSize + rowIndex}>
                <th scope="row" className={cellClass}>
                  {number.format(request.page * rowPageSize + rowIndex + 1)}
                </th>
                {row.map(({ text, length }, columnIndex) => (
                  <td key={preview.columns[columnIndex].index} className={cellClass}>
                    {text}
                    {length > vectorPageSize ? (
                      <span className="ml-1.5 text-muted-foreground">
                        ({number.format(length)} elements)
                      </span>
                    ) : null}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      );
  }
}

function Pager({
  label,
  page,
  total,
  pageSize,
  origin = 1,
  onChange,
}: {
  label: string;
  page: number;
  total: number;
  pageSize: number;
  origin?: number;
  onChange: (page: number) => void;
}) {
  const last = Math.ceil(total / pageSize) - 1;
  const start = page * pageSize + origin;
  const end = origin + total - 1;
  return (
    <form
      className="flex items-center gap-1"
      onSubmit={(event) => {
        event.preventDefault();
        const position = Number(new FormData(event.currentTarget).get("position"));
        if (position >= origin && position <= end)
          onChange(Math.floor((position - origin) / pageSize));
      }}
    >
      <Button
        type="button"
        variant="ghost"
        size="icon-xs"
        aria-label={`Previous ${label.toLowerCase()} page`}
        disabled={page === 0}
        onClick={() => onChange(page - 1)}
      >
        <ChevronLeft aria-hidden="true" />
      </Button>
      <label className="flex items-center gap-1">
        {label}
        {last > 0 ? (
          <Input
            type="number"
            min={origin}
            max={end}
            name="position"
            aria-label={`Jump to ${label.toLowerCase()}`}
            className="h-7 w-20 px-1.5 font-mono text-xs"
            key={start}
            defaultValue={start}
          />
        ) : (
          <span>{number.format(start)}</span>
        )}
      </label>
      <span className="tabular-nums">
        –{number.format(Math.min(end, start + pageSize - 1))} / {number.format(end)}
      </span>
      <Button
        type="button"
        variant="ghost"
        size="icon-xs"
        aria-label={`Next ${label.toLowerCase()} page`}
        disabled={page >= last}
        onClick={() => onChange(page + 1)}
      >
        <ChevronRight aria-hidden="true" />
      </Button>
    </form>
  );
}

function hexDump(bytes: Uint8Array, offset: number) {
  const lines: string[] = [];
  for (let index = 0; index < bytes.length; index += 16) {
    const row = bytes.subarray(index, index + 16);
    const address = (offset + index).toString(16).padStart(8, "0");
    const hex = Array.from(row, (byte) => byte.toString(16).padStart(2, "0")).join(" ");
    const ascii = Array.from(row, (byte) =>
      byte >= 32 && byte <= 126 ? String.fromCharCode(byte) : ".",
    ).join("");
    lines.push(`${address}  ${hex.padEnd(47)}  |${ascii}|`);
  }
  return lines.join("\n");
}
