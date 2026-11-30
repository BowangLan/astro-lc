import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Field, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { downloadArchiveProduct, saveFitsFile } from "./api";
import type { DownloadRequest, SearchMethod, SearchProduct, TargetSearch } from "./api";
import { useArchiveSearchContext } from "./archive-search-context";
import {
  downloadHistoryId,
  downloadHistoryOptions,
  getSavedDownload,
  rememberDownload,
} from "./history";

export function DownloadDialog({
  method,
  request,
  product,
  downloadId,
  trigger,
  onClose,
}: {
  method: SearchMethod;
  request: TargetSearch;
  product: SearchProduct;
  downloadId: string;
  trigger: HTMLButtonElement;
  onClose: () => void;
}) {
  const { onLoad, onLoaded } = useArchiveSearchContext();
  const fieldId = useId();
  const controller = useRef<AbortController | null>(null);
  const downloaded = useRef<{ id: string; file: File } | null>(null);
  const [sizeError, setSizeError] = useState(false);
  const [historyError, setHistoryError] = useState(false);
  const queryClient = useQueryClient();
  const download = useMutation({
    networkMode: "always",
    mutationFn: async ({
      body,
      signal,
      save,
    }: {
      body: DownloadRequest;
      signal: AbortSignal;
      save: boolean;
    }) => {
      const id = downloadHistoryId(body);
      const saved = await getSavedDownload(id).catch(() => undefined);
      signal.throwIfAborted();

      const file =
        saved ??
        (downloaded.current?.id === id
          ? downloaded.current.file
          : await downloadArchiveProduct(body, signal));
      downloaded.current = { id, file };
      let recorded = true;
      if (!saved) {
        recorded = await rememberDownload(body, product, file).then(
          () => true,
          () => false,
        );
        if (recorded)
          void queryClient.invalidateQueries({ queryKey: downloadHistoryOptions.queryKey });
      }
      signal.throwIfAborted();
      setHistoryError(!recorded);
      if (save) saveFitsFile(file);
      else await onLoad(file, product, signal, id);
      return recorded;
    },
  });

  useEffect(() => () => controller.current?.abort(), []);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (download.isPending) return;

    const selection = { search: request, download_id: downloadId };
    let body: DownloadRequest;
    if (method === "tesscut") {
      const form = new FormData(event.currentTarget);
      const height = Number(form.get("height"));
      const width = Number(form.get("width"));
      if (height * width > 10_000) {
        setSizeError(true);
        return;
      }
      setSizeError(false);
      body = { ...selection, method, cutout_size: [height, width] };
    } else {
      body = { ...selection, method };
    }

    const save = (event.nativeEvent as SubmitEvent).submitter?.getAttribute("value") === "save";
    setHistoryError(false);
    controller.current = new AbortController();
    download.mutate(
      { body, signal: controller.current.signal, save },
      {
        onSuccess: (recorded) => {
          if (recorded) {
            onClose();
            if (!save) onLoaded();
          }
        },
      },
    );
  }

  const isCutout = method === "tesscut";

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) {
          controller.current?.abort();
          onClose();
        }
      }}
    >
      <DialogContent
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          trigger.focus();
        }}
      >
        <DialogHeader>
          <DialogTitle>{isCutout ? "Download TESS Cutout" : "Download FITS File"}</DialogTitle>
          <DialogDescription className="wrap-anywhere">
            {isCutout
              ? [product.target_name, product.mission].filter(Boolean).join(" · ")
              : (product.product_filename ?? product.target_name)}
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={submit} className="space-y-4">
          {isCutout ? (
            <div className="space-y-2">
              <div className="grid grid-cols-2 gap-3">
                <Field className="gap-2">
                  <FieldLabel htmlFor={`${fieldId}-width`}>Width (pixels)</FieldLabel>
                  <Input
                    id={`${fieldId}-width`}
                    name="width"
                    type="number"
                    min={1}
                    max={10_000}
                    defaultValue={5}
                    required
                    disabled={download.isPending}
                  />
                </Field>
                <Field className="gap-2">
                  <FieldLabel htmlFor={`${fieldId}-height`}>Height (pixels)</FieldLabel>
                  <Input
                    id={`${fieldId}-height`}
                    name="height"
                    type="number"
                    min={1}
                    max={10_000}
                    defaultValue={5}
                    required
                    disabled={download.isPending}
                  />
                </Field>
              </div>
              {sizeError ? (
                <FieldError>The cutout area must be 10,000 pixels or less.</FieldError>
              ) : null}
            </div>
          ) : null}
          {historyError ? (
            <FieldError>
              Browser storage could not save this file to download history. You can still use the
              file in this session.
            </FieldError>
          ) : null}
          {download.isError ? <FieldError>{download.error.message}</FieldError> : null}
          {download.isPending ? (
            <p role="status" className="sr-only">
              Preparing FITS file.
            </p>
          ) : null}
          <DialogFooter>
            <Button type="submit" disabled={download.isPending} className="sm:order-last">
              {download.isPending ? (
                <Spinner aria-hidden="true" className="motion-reduce:animate-none" />
              ) : null}
              {download.isPending ? "Preparing file…" : "Load Into Studio"}
            </Button>
            {download.isPending ? (
              <DialogClose asChild>
                <Button type="button" variant="outline">
                  Cancel
                </Button>
              </DialogClose>
            ) : (
              <Button type="submit" value="save" variant="outline">
                Save FITS
              </Button>
            )}
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
