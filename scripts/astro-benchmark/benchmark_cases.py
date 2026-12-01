"""Benchmark case catalog, dataset-derived option builders, and per-case validation policies.

Keep module-level imports strictly stdlib-only so benchmark.py and benchmark_validation.py
can import CASE_VALIDATION_POLICIES under standard Python without scientific packages.
"""

from __future__ import annotations

import copy


def prf_priors(native):
    if native is None:
        raise ValueError("prf_priors requires the prepared native TargetPixelFile.")
    import numpy as np

    centroid_col, centroid_row = native.estimate_centroids(aperture_mask="pipeline")
    flux = native.flux.value
    background = native.flux_bkg.value
    return {
        "star_priors": [
            {
                "col": {
                    "kind": "gaussian",
                    "mean": float(np.nanmedian(centroid_col.value)),
                    "variance": float(np.nanstd(centroid_col.value) ** 2),
                },
                "row": {
                    "kind": "gaussian",
                    "mean": float(np.nanmedian(centroid_row.value)),
                    "variance": float(np.nanstd(centroid_row.value) ** 2),
                },
                "flux": {
                    "kind": "uniform",
                    "lower": float(0.5 * np.nanmax(flux[0])),
                    "upper": float(2 * np.nansum(flux[0]) + 1e-10),
                },
                "targetId": int(native.targetid),
            }
        ],
        "background_prior": {
            "flux": {
                "kind": "gaussian",
                "mean": float(np.nanmedian(background)),
                "variance": float(max(np.nanstd(background) ** 2, 1e-12)),
            }
        },
        "fit_background": True,
        "fit_focus": False,
        "fit_motion": False,
        "loss_function": "poisson",
        "optimizer_method": "powell",
        "max_iter": 50,
        "tol": 1e-4,
    }


def period_options(dataset, method, trials):
    time = dataset["time"]["values"]
    span = float(time[-1] - time[0])
    minimum, maximum = 0.5, 10.0
    # Place the desired last grid point strictly inside the range so both IEEE-754
    # implementations produce the same bounded workload even at floor boundaries.
    step = (1 / minimum - 1 / maximum) / (trials - 0.5)
    factor = step * span**2 / 0.1 if method == "bls" else step * 5 * span
    return {
        "minimumPeriod": minimum,
        "maximumPeriod": maximum,
        "frequencyFactor": factor,
        "durations": [0.1, 0.2],
        "flatten": False,
        "windowLength": 101,
    }


def fold_options(dataset, period):
    return {"period": period, "epoch": float(dataset["time"]["values"][0])}


PI_MENSAE_OPTIONS = {
    "windowLength": 1001, "excludeTimeRanges": [[1346, 1350]], "outlierSigma": 6,
    "period": 6.27, "epoch": 1325.504, "binSize": 5 / 1440,
}

PI_MENSAE_VALIDATION = {
    "mode": "tolerance",
    "fieldTolerances": {
        "binned.time": {"atol": 1e-12},
        **{f"{stage}.flux": {"atol": 5e-8} for stage in ("flattened", "masked", "clipped", "folded", "binned")},
        **{f"{stage}.fluxError": {"atol": 5e-12} for stage in ("flattened", "masked", "clipped", "folded")},
        "binned.fluxError": {"atol": 3e-12},
    },
    "reason": "Native SPOC float32 flatten/division and SciPy Savitzky-Golay roundoff; frontend flux is float64. Cadence membership/counts, period and epoch remain exact. Only bin midpoint arithmetic allows 1e-12 days; folding phase is exact.",
}

# Deterministic cases omit "validation" and default to zero-tolerance bitwise ("exact") equality.
# Only solver/FFT/spline-backed cases with documented backend precision differences
# or upstream API asymmetries declare explicit per-field tolerances or optional fields.
BENCHMARK_CASES = (
    {
        "id": "transit-pi-mensae-tutorial",
        "operation": "workflow.transit",
        "datasetId": "pi-mensae-pdc-sector1",
        "options": PI_MENSAE_OPTIONS,
        "validation": PI_MENSAE_VALIDATION,
        "notes": [
            "Full Sector 1 SPOC PDC input; quality bitmask 17087 applied during preparation, no cadence subsampling.",
            "Timed: flatten 1001, exclude 1346–1350 d, clip 6 sigma, fold at 6.27 d / epoch 1325.504, bin 5 min.",
            "Lightkurve retains SPOC float32 flux and byteOrder; TypeScript, Rust, and PyO3 compute from exact represented values using the frontend float64 contract. Validation checks every stage and exact many-to-one bin membership.",
            "No period search is timed: this tutorial uses a known period and epoch. Browser/FITS transport is exercised separately by the parity suite.",
        ],
    },
    {
        "id": "bin-pi-mensae-5min",
        "operation": "lightcurve.bin",
        "datasetId": "pi-mensae-pdc-sector1",
        "options": {"period": 6.27, "epoch": 1325.504, "binSize": 5 / 1440},
        "validation": {"mode": "tolerance", "fieldTolerances": {
            "time": {"atol": 1e-12},
        }, "reason": "Astropy phase-bin midpoint time roundoff. Flux means, RMS uncertainties, counts, bin edges and cadence membership are exact."},
        "notes": ["Known-period folding of the same float64 raw PDC values is prepared outside timing. Only 5-minute binning is timed; no flattening or clipping in this standalone operation.", "TypeScript, Rust, and PyO3 include bin membership in the timed API; Lightkurve lineage is recovered only during untimed validation."],
    },
    {
        "id": "sap-kepler-sum",
        "operation": "photometry.sap",
        "datasetId": "kepler-pixels-473",
        "options": {"aperture_mask": "pipeline", "flux_method": "sum", "centroid_method": "moments"},
    },
    {
        "id": "sap-k2-mean",
        "operation": "photometry.sap",
        "datasetId": "k2-pixels-512",
        "options": {"aperture_mask": "pipeline", "flux_method": "mean", "centroid_method": "moments"},
    },
    {
        "id": "pld-kepler-default",
        "operation": "correctors.pld",
        "datasetId": "kepler-pixels-473",
        "options": {"random_seed": 42},
    },
    {
        "id": "pld-k2-order1-pca4",
        "operation": "correctors.pld",
        "datasetId": "k2-pixels-512",
        "options": {"pld_order": 1, "pca_components": 4, "random_seed": 42},
    },
    {
        "id": "sff-k2-windows20",
        "operation": "correctors.sff",
        "datasetId": "k2-pixels-512",
        "options": {"windows": 20, "bins": 5, "timescale": 1.5, "restore_trend": False, "random_seed": 42},
        "notes": ["Fixed pipeline SAP input and centroids prepared once outside timing."],
    },
    {
        "id": "cbv-kepler-gaussian8",
        "operation": "correctors.cbv",
        "datasetId": "kepler-cbv-469",
        "options": {
            "solver": "gaussian_prior",
            "cbv_type": ["SingleScale"],
            "cbv_indices": [list(range(1, 9))],
            "alpha": 1e-4,
        },
    },
    {
        "id": "prf-kepler-powell8",
        "operation": "photometry.prf",
        "datasetId": "kepler-prf-8",
        "options": lambda dataset, native: prf_priors(native),
        "notes": [
            "Eight real cadences, one star, background fitted; 50 Powell iterations maximum.",
            "Both initialize each frame from priors by default. TypeScript also estimates flux uncertainties and supports opt-in warm starts; native TPFModel.fit returns no uncertainties.",
            "Native calls Lightkurve TPFModel.fit sequentially; PRFPhotometry.run(parallel=False) uses removed itertools.imap in Lightkurve 2.6.0.",
        ],
        "validation": {
            "mode": "tolerance",
            "fieldTolerances": {
                "flux": {"rtol": 1e-6, "atol": 1e-2},
                "fluxError": {"rtol": 1e-5, "atol": 1e-2},
            },
            "optionalFields": ["fluxError"],
            "reason": (
                "FITPACK bicubic spline / libm log differences perturb Powell's line search "
                "(measured max rel ~4.2e-8 in flux); native Lightkurve TPFModel.fit omits fluxError."
            ),
        },
    },
    {
        "id": "flatten-tess-window101",
        "operation": "lightcurve.flatten",
        "datasetId": "tess-curve-4096",
        "options": {"windowLength": 101, "polyorder": 2, "breakTolerance": 5, "iterations": 3, "sigma": 3},
        "validation": {
            "mode": "tolerance",
            "fieldTolerances": {
                "flux": {"rtol": 1e-11, "atol": 1e-12},
                "fluxError": {"rtol": 1e-11, "atol": 1e-12},
                "trend": {"rtol": 1e-11, "atol": 1e-12},
            },
            "reason": (
                "Clipping masks, segment cuts, anchors, interpolation, and division match identically; "
                "residual differences (~1.5e-13 rel) come from SciPy LAPACK dgelsd Savitzky-Golay coefficients "
                "and NI_Correlate1D / NumPy reduction order."
            ),
        },
    },
    {
        "id": "flatten-tess-window301",
        "operation": "lightcurve.flatten",
        "datasetId": "tess-curve-4096",
        "options": {"windowLength": 301, "polyorder": 2, "breakTolerance": 5, "iterations": 3, "sigma": 3},
        "validation": {
            "mode": "tolerance",
            "fieldTolerances": {
                "flux": {"rtol": 1e-10, "atol": 1e-12},
                "fluxError": {"rtol": 1e-10, "atol": 1e-12},
                "trend": {"rtol": 1e-10, "atol": 1e-12},
            },
            "reason": (
                "Clipping masks, segment cuts, anchors, interpolation, and division match identically; "
                "residual differences (~2.2e-12 rel) are dominated by SciPy's unscaled Vandermonde dgelsd "
                "Savitzky-Golay solve, which has larger coefficient error than TypeScript's scaled solver."
            ),
        },
    },
    {
        "id": "fold-tess-period3",
        "operation": "lightcurve.fold",
        "datasetId": "tess-curve-4096",
        "options": lambda dataset, native: fold_options(dataset, 3.0),
    },
    {
        "id": "outliers-tess-sigma5",
        "operation": "lightcurve.outliers",
        "datasetId": "tess-curve-4096",
        "options": {},
        "notes": ["Production TypeScript mask uses iterative 5-sigma clipping, up to five iterations."],
    },
    {
        "id": "bls-tess-grid1024",
        "operation": "periodogram.bls",
        "datasetId": "tess-curve-4096",
        "options": lambda dataset, native: period_options(dataset, "bls", 1024),
        "notes": [
            "1024 common trial periods, 0.5–10 days, durations 0.1 and 0.2 days; no flattening.",
            "TypeScript ports the Astropy fast BLS likelihood search and reference ARM64 contracted multiply-add operations.",
        ],
    },
    {
        "id": "lomb-scargle-tess-grid1024",
        "operation": "periodogram.lomb-scargle",
        "datasetId": "tess-curve-4096",
        "options": lambda dataset, native: period_options(dataset, "lomb-scargle", 1024),
        "notes": [
            "1024 common trial periods, 0.5–10 days; no flattening.",
            "Both providers report equal-weight amplitude power using fast low-rank NUFFT LS; floating-point implementations may differ.",
        ],
        "validation": {
            "mode": "tolerance",
            "fieldTolerances": {
                "power": {"rtol": 1e-12, "atol": 1e-13},
            },
            "reason": (
                "Trial period grid is exact; residual power differences (~1.1e-14 rel, max abs ~5.3e-15) "
                "come from NumPy PocketFFT / BLAS / libm trigonometric moment construction in Astropy 8 LRA NUFFT."
            ),
        },
    },
)

CASE_VALIDATION_POLICIES = {
    spec["id"]: spec["validation"]
    for spec in BENCHMARK_CASES
    if "validation" in spec
}


def build_cases(datasets, natives):
    """Resolve BENCHMARK_CASES into concrete JSON-serializable manifest case entries."""
    cases = []
    seen = set()
    for spec in BENCHMARK_CASES:
        case_id = spec["id"]
        if case_id in seen:
            raise ValueError(f"Duplicate benchmark case id: {case_id}.")
        seen.add(case_id)
        dataset_id = spec["datasetId"]
        if dataset_id not in datasets:
            raise ValueError(f"Case {case_id} references unknown prepared dataset {dataset_id}.")
        raw_options = spec["options"]
        options = (
            raw_options(datasets[dataset_id], natives.get(dataset_id))
            if callable(raw_options)
            else copy.deepcopy(raw_options)
        )
        case = {
            "id": case_id,
            "operation": spec["operation"],
            "datasetId": dataset_id,
            "options": options,
        }
        if "notes" in spec:
            case["notes"] = list(spec["notes"])
        if "validation" in spec:
            case["validation"] = copy.deepcopy(spec["validation"])
        cases.append(case)
    return cases
