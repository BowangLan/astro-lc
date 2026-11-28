import { useMutation } from "@tanstack/react-query";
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
import { downloadArchiveProduct } from "./api";
import type { DownloadRequest, SearchMethod, SearchProduct, TargetSearch } from "./api";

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
  const fieldId = useId();
  const controller = useRef<AbortController | null>(null);
  const [sizeError, setSizeError] = useState(false);
  const download = useMutation({
    mutationFn: ({ body, signal }: { body: DownloadRequest; signal: AbortSignal }) =>
      downloadArchiveProduct(body, signal),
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

    controller.current = new AbortController();
    download.mutate({ body, signal: controller.current.signal }, { onSuccess: onClose });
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
          <DialogTitle>{isCutout ? "Download TESS cutout" : "Download FITS file"}</DialogTitle>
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
          {download.isError ? <FieldError>{download.error.message}</FieldError> : null}
          {download.isPending ? (
            <p role="status" className="sr-only">
              Preparing FITS file.
            </p>
          ) : null}
          <DialogFooter>
            <DialogClose asChild>
              <Button type="button" variant="outline">
                Cancel
              </Button>
            </DialogClose>
            <Button type="submit" disabled={download.isPending}>
              {download.isPending ? (
                <Spinner aria-hidden="true" className="motion-reduce:animate-none" />
              ) : null}
              {download.isPending ? "Preparing file…" : "Download"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
