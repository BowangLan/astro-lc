import type { ProductSearch, SearchTarget, TargetSearch } from "./api";

interface FilterField {
  name: keyof Omit<ProductSearch, "target" | "cadence">;
  label: string;
  placeholder?: string;
  wholeNumber?: boolean;
  decimal?: boolean;
}

const sectorField = { name: "sector", label: "TESS sectors", placeholder: "e.g. 14, 15" } as const;

export const tesscutFields = [sectorField] satisfies FilterField[];

export const productFields = [
  { name: "mission", label: "Missions", placeholder: "Kepler, K2, TESS" },
  { name: "author", label: "Authors", placeholder: "e.g. SPOC, QLP" },
  { name: "exptime", label: "Exposure time", placeholder: "long, short, fast, or seconds" },
  { name: "radius", label: "Radius (arcsec)", decimal: true },
  { name: "quarter", label: "Kepler quarters", placeholder: "e.g. 0, 1" },
  { name: "month", label: "Kepler months", placeholder: "1–4, e.g. 1, 2" },
  { name: "campaign", label: "K2 campaigns", placeholder: "e.g. 5, 6" },
  sectorField,
  { name: "limit", label: "Result limit", wholeNumber: true },
] satisfies FilterField[];

function field(form: FormData, name: string): string {
  return String(form.get(name) ?? "").trim();
}

function textList(value: string): string | string[] | undefined {
  const items = value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
  return items.length === 1 ? items[0] : items.length > 0 ? items : undefined;
}

function numberList(value: string, label: string, range?: [number, number]) {
  if (!value) return undefined;
  const numbers = value.split(",").map((item) => item.trim());
  if (numbers.some((item) => !/^\d+$/.test(item) || !Number.isSafeInteger(Number(item)))) {
    throw new Error(`${label} must be comma-separated whole numbers.`);
  }
  const values = numbers.map(Number);
  if (range && values.some((number) => number < range[0] || number > range[1])) {
    throw new Error(`${label} must be between ${range[0]} and ${range[1]}.`);
  }
  return values.length === 1 ? values[0] : values;
}

export function readTargetSearch(form: FormData): TargetSearch {
  const value = field(form, "target");
  if (!value) throw new Error("Enter a target name, catalog ID, or sky coordinates.");
  const target: SearchTarget =
    /^\d+$/.test(value) && Number.isSafeInteger(Number(value)) ? Number(value) : value;
  return { target, sector: numberList(field(form, "sector"), "TESS sectors") };
}

export function readProductSearch(form: FormData): ProductSearch {
  const request = readTargetSearch(form);
  const radius = field(form, "radius");
  const limit = field(form, "limit");
  const exposure = field(form, "exptime").toLowerCase();
  let exptime: ProductSearch["exptime"];

  if (exposure === "fast" || exposure === "short" || exposure === "long" || exposure === "ffi") {
    exptime = exposure;
  } else if (exposure) {
    exptime = Number(exposure);
    if (!Number.isFinite(exptime) || exptime < 0) {
      throw new Error("Enter exposure time as a cadence or a number of seconds.");
    }
  }

  return {
    ...request,
    mission: textList(field(form, "mission")),
    author: textList(field(form, "author")),
    radius: radius ? Number(radius) : undefined,
    exptime,
    quarter: numberList(field(form, "quarter"), "Kepler quarters"),
    month: numberList(field(form, "month"), "Kepler months", [1, 4]),
    campaign: numberList(field(form, "campaign"), "K2 campaigns"),
    limit: limit ? Number(limit) : undefined,
  };
}

export type { FilterField };
