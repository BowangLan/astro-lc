import { channelToModuleOutput } from "@/lib/photometry/prf/prf-spline";
import type { FitsObservation } from "./fits";
import type { ActiveLayerConfig, LightCurveMethod, MaskPreset } from "./light-curve-layer";

export interface MethodConstraintStatus {
  method: LightCurveMethod;
  available: boolean;
  /** True when the method's Lightkurve FITS preconditions pass, even if integration is deferred. */
  fitsCompatible: boolean;
  integrationPending?: boolean;
  reason?: string;
  warnings: string[];
}

export interface ObservationCapabilities {
  mission: string | null;
  isKeplerOrK2: boolean;
  isTess: boolean;
  hasPixelFrames: boolean;
  hasQuality: boolean;
  hasPipelineMask: boolean;
  isPipelineMaskEmpty: boolean;
  hasCentroids: boolean;
  hasFluxBkg: boolean;
  hasPosCorr: boolean;
  hasRealCadenceNo: boolean;
  isElectronPerSecond: boolean;
  prfChannel: number | null;
  prfModuleOutput: { module: number; output: number } | null;
  seriesNames: string[];
  methods: Record<LightCurveMethod, MethodConstraintStatus>;
}

const ELECTRON_PER_SECOND_UNITS = new Set([
  "e-/s",
  "electron/s",
  "electron / s",
  "electron / second",
  "electrons/s",
  "electrons / s",
  "e- s-1",
  "e- s^-1",
  "electron s-1",
]);

export function isElectronPerSecondUnit(unit: string | null | undefined): boolean {
  if (!unit) return false;
  return ELECTRON_PER_SECOND_UNITS.has(unit.trim().toLowerCase());
}

function normalizeMission(mission: string | null | undefined): string | null {
  if (!mission) return null;
  const trimmed = mission.trim();
  if (!trimmed) return null;
  const upper = trimmed.toUpperCase();
  if (upper === "KEPLER") return "Kepler";
  if (upper === "K2") return "K2";
  if (upper === "TESS") return "TESS";
  return trimmed;
}

export function evaluateObservationCapabilities(
  observation: FitsObservation,
): ObservationCapabilities {
  const mission = normalizeMission(observation.mission);
  const isKeplerOrK2 = mission === "Kepler" || mission === "K2";
  const isTess = mission === "TESS";
  const frames = observation.pixelFrames;
  const meta = observation.metadata;

  const hasPixelFrames = frames !== null;
  const hasQuality = observation.quality !== null;
  const hasPipelineMask = Boolean(frames?.pipelineMask?.some(Boolean));
  const isPipelineMaskEmpty = Boolean(frames?.pipelineMask && !frames.pipelineMask.some(Boolean));
  const hasCentroids = Boolean(observation.centroids);
  const hasFluxBkg = Boolean(frames?.background);
  const hasPosCorr = Boolean(frames?.posCorr1 && frames?.posCorr2);
  const hasRealCadenceNo = meta?.hasRealCadenceNo ?? false;

  const seriesNames = observation.series
    .filter((item) => item.flux.some(Number.isFinite))
    .map((item) => item.name);

  const primaryUnit = frames?.unit ?? observation.series[0]?.unit ?? null;
  const isElectronPerSecond = isElectronPerSecondUnit(primaryUnit);

  const prfChannel = meta?.channel ?? null;
  let prfModuleOutput: { module: number; output: number } | null = null;
  if (prfChannel !== null && Number.isInteger(prfChannel) && prfChannel >= 1 && prfChannel <= 84) {
    prfModuleOutput = channelToModuleOutput(prfChannel);
  }

  // SAP constraints
  const sapStatus: MethodConstraintStatus = hasPixelFrames
    ? {
        method: "sap",
        available: true,
        fitsCompatible: true,
        warnings: isPipelineMaskEmpty
          ? ["The FITS APERTURE extension is empty; default mask will fall back to threshold."]
          : [],
      }
    : {
        method: "sap",
        available: false,
        fitsCompatible: false,
        reason: "Requires a Target Pixel File with pixel frames.",
        warnings: [],
      };

  // PLD constraints
  const pldStatus: MethodConstraintStatus = hasPixelFrames
    ? {
        method: "pld",
        available: true,
        fitsCompatible: true,
        warnings: isPipelineMaskEmpty
          ? ["The FITS APERTURE extension is empty; pipeline mask option is unavailable."]
          : [],
      }
    : {
        method: "pld",
        available: false,
        fitsCompatible: false,
        reason: "Requires a Target Pixel File with pixel frames.",
        warnings: [],
      };

  // SFF constraints
  const sffWarnings: string[] = [];
  if (isTess) {
    sffWarnings.push(
      "Lightkurve warns that SFF is not suitable for TESS data because spacecraft motion does not proceed along a consistent arc.",
    );
  }
  const sffAvailable = hasPixelFrames || (hasCentroids && seriesNames.length > 0);
  const sffStatus: MethodConstraintStatus = sffAvailable
    ? {
        method: "sff",
        available: true,
        fitsCompatible: true,
        warnings: sffWarnings,
      }
    : {
        method: "sff",
        available: false,
        fitsCompatible: false,
        reason:
          "Requires pixel frames or a light curve with centroid columns (MOM_CENTR1/MOM_CENTR2).",
        warnings: sffWarnings,
      };

  // CBV constraints (Lightkurve FITS checks + deferred external CBV integration)
  let cbvFitsReason: string | undefined;
  const cbvWarnings: string[] = [];
  if (!hasPixelFrames && seriesNames.length === 0) {
    cbvFitsReason = "Requires pixel frames or an extracted flux series.";
  } else if (!mission || !["Kepler", "K2", "TESS"].includes(mission)) {
    cbvFitsReason = "CBV correction only supports Kepler, K2, and TESS missions.";
  } else if (mission === "Kepler") {
    const hasChannelOrModOut =
      prfModuleOutput !== null || (meta?.module != null && meta?.output != null);
    if (meta?.quarter == null || !hasChannelOrModOut) {
      cbvFitsReason =
        "Kepler CBVs require QUARTER and CHANNEL (or MODULE and OUTPUT) FITS header keywords.";
    }
  } else if (mission === "K2") {
    const hasChannelOrModOut =
      prfModuleOutput !== null || (meta?.module != null && meta?.output != null);
    if (meta?.campaign == null || !hasChannelOrModOut) {
      cbvFitsReason =
        "K2 CBVs require CAMPAIGN and CHANNEL (or MODULE and OUTPUT) FITS header keywords.";
    }
  } else if (mission === "TESS") {
    if (meta?.sector == null || meta?.camera == null || meta?.ccd == null) {
      cbvFitsReason = "TESS CBVs require SECTOR, CAMERA, and CCD FITS header keywords.";
    }
  }
  if (!cbvFitsReason && primaryUnit && !isElectronPerSecond) {
    cbvFitsReason = `Lightkurve CBVCorrector requires flux in e-/s units (found "${primaryUnit}").`;
  }
  if (!cbvFitsReason && !hasRealCadenceNo) {
    cbvWarnings.push(
      "CADENCENO is missing or zero-filled; CBV interpolation would be required instead of cadence alignment.",
    );
  }
  const cbvFitsCompatible = !cbvFitsReason;
  const cbvStatus: MethodConstraintStatus = {
    method: "cbv",
    available: false,
    fitsCompatible: cbvFitsCompatible,
    integrationPending: true,
    reason: cbvFitsReason ?? "External STScI CBV FITS calibration is not integrated yet.",
    warnings: cbvWarnings,
  };

  // PRF constraints (Kepler/K2-only in Lightkurve + deferred external PRF integration)
  let prfFitsReason: string | undefined;
  const prfWarnings: string[] = [];
  if (!hasPixelFrames) {
    prfFitsReason = "Requires a Kepler or K2 Target Pixel File with pixel frames.";
  } else if (!isKeplerOrK2) {
    prfFitsReason =
      "PRF photometry is only supported for Kepler and K2 Target Pixel Files (Lightkurve implements it exclusively on KeplerTargetPixelFile).";
  } else if (prfModuleOutput === null) {
    prfFitsReason =
      "FITS header is missing a valid Kepler CHANNEL keyword (1–84) required to locate the PRF calibration.";
  } else {
    prfWarnings.push(
      `Kepler Channel ${prfChannel} (Module ${prfModuleOutput.module}.${prfModuleOutput.output}). PRF fitting is experimental in Lightkurve.`,
    );
  }
  const prfFitsCompatible = !prfFitsReason;
  const prfStatus: MethodConstraintStatus = {
    method: "prf",
    available: false,
    fitsCompatible: prfFitsCompatible,
    integrationPending: true,
    reason: prfFitsReason ?? "External STScI Kepler PRF FITS calibration is not integrated yet.",
    warnings: prfWarnings,
  };

  return {
    mission,
    isKeplerOrK2,
    isTess,
    hasPixelFrames,
    hasQuality,
    hasPipelineMask,
    isPipelineMaskEmpty,
    hasCentroids,
    hasFluxBkg,
    hasPosCorr,
    hasRealCadenceNo,
    isElectronPerSecond,
    prfChannel,
    prfModuleOutput,
    seriesNames,
    methods: {
      sap: sapStatus,
      pld: pldStatus,
      sff: sffStatus,
      cbv: cbvStatus,
      prf: prfStatus,
    },
  };
}

function validateMaskChoice(
  label: string,
  mask: MaskPreset,
  customPixels: readonly number[] | undefined,
  capabilities: ObservationCapabilities,
  pixelCount: number,
  minCustomPixels = 1,
): string[] {
  const errors: string[] = [];
  if (mask === "pipeline" && capabilities.isPipelineMaskEmpty) {
    errors.push(`${label} cannot use "pipeline" because the FITS APERTURE mask is empty.`);
  }
  if (mask === "custom") {
    const count = customPixels?.length ?? 0;
    if (count < minCustomPixels) {
      errors.push(
        minCustomPixels === 1
          ? `${label} requires at least 1 selected pixel when using a custom mask.`
          : `${label} requires at least ${minCustomPixels} selected pixels for centroid motion.`,
      );
    }
    if (customPixels?.some((i) => !Number.isInteger(i) || i < 0 || i >= pixelCount)) {
      errors.push(`${label} contains an out-of-range pixel index.`);
    }
  }
  return errors;
}

export function validateLayerConfig(
  config: ActiveLayerConfig,
  observation: FitsObservation,
): string[] {
  const capabilities = evaluateObservationCapabilities(observation);
  const status = capabilities.methods[config.method];
  if (!status.available) {
    return [status.reason ?? `${config.method.toUpperCase()} is unavailable for this observation.`];
  }

  const errors: string[] = [];
  const frames = observation.pixelFrames;
  const pixelCount = frames ? frames.width * frames.height : 0;

  if (config.method === "sap") {
    errors.push(
      ...validateMaskChoice(
        "Aperture mask",
        config.apertureMask,
        config.customPixels,
        capabilities,
        pixelCount,
        1,
      ),
    );
    if (config.apertureMask === "threshold") {
      if (!Number.isFinite(config.threshold) || config.threshold < 0) {
        errors.push("Threshold sigma must be a finite non-negative number.");
      }
      if (
        config.referencePixelMode === "custom" &&
        (!Number.isFinite(config.referencePixelCol) || !Number.isFinite(config.referencePixelRow))
      ) {
        errors.push("Reference pixel coordinates must be finite numbers.");
      }
    }
    return errors;
  }

  if (config.method === "pld") {
    errors.push(
      ...validateMaskChoice(
        "Target aperture mask",
        config.apertureMask,
        config.customPixels,
        capabilities,
        pixelCount,
        1,
      ),
      ...(config.pldApertureMask === "auto"
        ? []
        : validateMaskChoice(
            "PLD regressor mask",
            config.pldApertureMask,
            config.pldCustomPixels,
            capabilities,
            pixelCount,
            1,
          )),
      ...validateMaskChoice(
        "Background mask",
        config.backgroundApertureMask,
        config.backgroundCustomPixels,
        capabilities,
        pixelCount,
        0,
      ),
    );
    if (config.apertureMask === "empty") {
      errors.push("Target aperture mask cannot be empty.");
    }
    if (config.pldOrder !== null && (!Number.isInteger(config.pldOrder) || config.pldOrder < 1)) {
      errors.push("PLD order must be an integer of at least 1 (or blank for automatic).");
    }
    if (
      config.pcaComponents !== null &&
      (!Number.isInteger(config.pcaComponents) || config.pcaComponents < 1)
    ) {
      errors.push("PCA components must be an integer of at least 1 (or blank for automatic).");
    }
    if (
      config.splineNKnots !== null &&
      (!Number.isInteger(config.splineNKnots) || config.splineNKnots < 1)
    ) {
      errors.push("Spline knots must be an integer of at least 1 (or blank for automatic).");
    }
    if (!Number.isInteger(config.splineDegree) || config.splineDegree < 1) {
      errors.push("Spline degree must be an integer of at least 1.");
    }
    if (!Number.isFinite(config.sigma) || config.sigma <= 0) {
      errors.push("Sigma clipping threshold must be greater than 0.");
    }
    if (!Number.isInteger(config.niters) || config.niters < 1) {
      errors.push("Clipping iterations (niters) must be an integer of at least 1.");
    }
    if (config.randomSeed !== null && !Number.isInteger(config.randomSeed)) {
      errors.push("Random seed must be an integer (or blank).");
    }
    return errors;
  }

  // SFF validation
  if (config.inputSource === "tpf") {
    if (!capabilities.hasPixelFrames) {
      errors.push("Pixel aperture extraction requires a Target Pixel File.");
    } else {
      errors.push(
        ...validateMaskChoice(
          "Aperture mask",
          config.apertureMask,
          config.customPixels,
          capabilities,
          pixelCount,
          2,
        ),
      );
      if (config.apertureMask === "empty") {
        errors.push("SFF aperture mask cannot be empty.");
      }
    }
  } else {
    if (!capabilities.hasCentroids) {
      errors.push("Series input requires FITS centroid columns (MOM_CENTR1/MOM_CENTR2).");
    }
    if (!config.seriesName || !capabilities.seriesNames.includes(config.seriesName)) {
      errors.push("Select a valid source flux column.");
    }
  }
  if (!Number.isInteger(config.windows) || config.windows < 1) {
    errors.push("Windows must be an integer of at least 1.");
  }
  if (!Number.isInteger(config.bins) || config.bins < 2) {
    errors.push("Arclength bins must be an integer of at least 2.");
  }
  if (!Number.isFinite(config.timescale) || config.timescale <= 0) {
    errors.push("Timescale must be a positive number in days.");
  }
  if (!Number.isInteger(config.degree) || config.degree < 1) {
    errors.push("Spline degree must be an integer of at least 1.");
  }
  if (config.breakindex) {
    const n = observation.time.length;
    if (config.breakindex.some((idx) => !Number.isInteger(idx) || idx < 0 || idx >= n)) {
      errors.push(`Break indices must be integers between 0 and ${Math.max(0, n - 1)}.`);
    }
  }
  if (!Number.isFinite(config.sigma) || config.sigma <= 0) {
    errors.push("Sigma clipping threshold must be greater than 0.");
  }
  if (!Number.isInteger(config.niters) || config.niters < 1) {
    errors.push("Clipping iterations (niters) must be an integer of at least 1.");
  }
  if (config.randomSeed !== null && !Number.isInteger(config.randomSeed)) {
    errors.push("Random seed must be an integer (or blank).");
  }
  return errors;
}
