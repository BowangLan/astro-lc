"""Native Lightkurve benchmark adapter. One request/response JSON document per process."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

from benchmark_timing import measure_benchmark
from transit_reference import run_native_transit, native_bin_columns, native_transit_columns

OPERATIONS = {
    "workflow.transit", "lightcurve.bin",
    "photometry.sap", "photometry.prf", "correctors.pld", "correctors.sff", "correctors.cbv",
    "lightcurve.flatten", "lightcurve.fold", "lightcurve.outliers", "periodogram.bls", "periodogram.lomb-scargle",
}


def numeric(descriptor, dtype=None):
    import numpy as np
    target = np.dtype(dtype or descriptor["dtype"])
    if dtype is None:
        target = target.newbyteorder(descriptor.get("byteOrder", "="))
    return np.asarray([np.nan if value is None else value for value in descriptor["values"]], dtype=target)


def lightcurve(data, preserve_dtype=False):
    import astropy.units as u
    import lightkurve as lk
    from astropy.time import Time
    metadata = data["timeMetadata"]
    return lk.LightCurve(
        time=Time(numeric(data["time"]), format=metadata.get("format", "jd"), scale=metadata.get("scale", "tdb")),
        flux=numeric(data["flux"], None if preserve_dtype else "float64") * u.electron / u.second,
        flux_err=numeric(data["fluxError"], None if preserve_dtype else "float64") * u.electron / u.second,
        cadenceno=numeric(data["cadenceno"]),
        meta={"MISSION": data["mission"]},
    )


def native_prior(spec):
    from lightkurve.prf import FixedValuePrior, GaussianPrior, UniformPrior
    if spec["kind"] == "gaussian":
        return GaussianPrior(mean=spec["mean"], var=spec["variance"])
    if spec["kind"] == "uniform":
        return UniformPrior(lb=spec["lower"], ub=spec["upper"])
    return FixedValuePrior(value=spec["value"])


def prf_callable(data, options):
    import numpy as np
    from lightkurve.prf import KeplerPRF, TPFModel, StarPrior, BackgroundPrior, FocusPrior, MotionPrior
    if options.get("loss_function", "poisson") != "poisson":
        raise ValueError("Native PRF benchmark currently supports only Poisson loss.")
    if options.get("fit_focus", False) or options.get("fit_motion", False):
        raise ValueError("Native PRF benchmark currently fixes focus and motion.")
    frames = data["pixelFrames"]
    shape = (len(data["time"]["values"]), frames["height"], frames["width"])
    flux = numeric(frames["values"]).reshape(shape)
    background = numeric(frames["background"]).reshape(shape) if frames.get("background") else None
    calibration = data["calibration"]
    hdus = [{**hdu, "array": numeric(hdu["data"]).reshape((hdu["height"], hdu["width"]))} for hdu in calibration["hdus"]]
    pos_corr1 = numeric(data["posCorr1"]) if data.get("posCorr1") else None
    pos_corr2 = numeric(data["posCorr2"]) if data.get("posCorr2") else None

    class InMemoryKeplerPRF(KeplerPRF):
        """Only redirect calibration I/O; interpolation/model evaluation stay upstream."""
        def _read_prf_calibration_file(self, _path, extension):
            hdu = hdus[extension - 1]
            return hdu["array"], hdu["crval1p"], hdu["crval2p"], hdu["cdelt1p"], hdu["cdelt2p"]

    def run():
        prf = InMemoryKeplerPRF(channel=data["channel"], shape=shape[1:], column=frames["column"], row=frames["row"])
        stars = [StarPrior(col=native_prior(spec["col"]), row=native_prior(spec["row"]),
                           flux=native_prior(spec["flux"]), targetid=spec.get("targetId")) for spec in options["star_priors"]]
        model = TPFModel(star_priors=stars, background_prior=BackgroundPrior(flux=native_prior(options["background_prior"]["flux"])),
                         focus_prior=FocusPrior(), motion_prior=MotionPrior(), prfmodel=prf,
                         fit_background=options.get("fit_background", True), fit_focus=False, fit_motion=False)
        images = flux + background if background is not None else flux
        cadences = options.get("cadences") or range(len(images))
        fits = [(index, model.fit(images[index], method=options.get("optimizer_method", "powell"),
                          pos_corr1=None if pos_corr1 is None else pos_corr1[index],
                          pos_corr2=None if pos_corr2 is None else pos_corr2[index],
                          tol=options.get("tol", 1e-4), options={"maxiter": options.get("max_iter", 50)}))
                for index in cadences]
        result = np.full(len(images), np.nan, dtype=np.float64)
        for index, fitted in fits:
            result[index] = fitted.stars[options.get("star_index", 0)].flux
        return result
    return run


def trial_periods(lc, options, method):
    import numpy as np
    span = float(lc.time.value[-1] - lc.time.value[0])
    minimum, maximum = options["minimumPeriod"], options["maximumPeriod"]
    step = options["frequencyFactor"] * min(options["durations"]) / span ** 2 if method == "bls" else options["frequencyFactor"] / (5 * span)
    count = 1 + math.floor((1 / minimum - 1 / maximum) / step)
    return 1 / (1 / minimum - step * np.arange(count, dtype=np.float64))


def prepare_callable(data, case, validation=False):
    import lightkurve as lk
    import numpy as np
    operation, options = case["operation"], dict(case.get("options", {}))
    options.pop("random_seed", None)
    notes = []
    if operation in {"photometry.sap", "correctors.pld"}:
        source_path = Path(data["sourceFitsPath"])
        expected_sha = data.get("provenance", {}).get("preparedFitsSha256")
        with source_path.open("rb") as source:
            actual_sha = hashlib.file_digest(source, "sha256").hexdigest()
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(f"Prepared FITS hash mismatch: {source_path}; rerun preparation.")
        tpf = lk.read(source_path, quality_bitmask="none")
        if operation == "photometry.sap":
            return lambda: tpf.extract_aperture_photometry(**options), notes
        return lambda: lk.correctors.PLDCorrector(tpf).correct(**options), notes
    if operation == "photometry.prf":
        notes.append("Lightkurve TPFModel.fit called sequentially; fresh in-memory KeplerPRF interpolation and model construction included; calibration I/O excluded.")
        notes.append("Both initialize each frame from priors by default. TypeScript also estimates flux uncertainties and supports opt-in warm starts; native TPFModel.fit returns no uncertainties.")
        return prf_callable(data, options), notes
    if operation == "correctors.sff":
        lc = lightcurve(data, preserve_dtype=True)
        centroid_col, centroid_row = numeric(data["centroidCol"]), numeric(data["centroidRow"])
        return lambda: lk.correctors.SFFCorrector(lc).correct(centroid_col=centroid_col, centroid_row=centroid_row, **options), notes
    lc = lightcurve(data, preserve_dtype=operation == "workflow.transit")
    if operation in {"workflow.transit", "lightcurve.bin"}:
        lc["source_index"] = numeric(data["sourceIndices"])
        if operation == "workflow.transit":
            return lambda: run_native_transit(lc, options), notes
        import astropy.units as u
        folded = lc.fold(period=options["period"], epoch_time=options["epoch"])
        return lambda: {"folded": folded, "binned": folded.bin(time_bin_size=options["binSize"] * u.day)}, notes
    if validation and operation == "lightcurve.fold":
        lc["source_index"] = numeric(data["sourceIndices"])
    if operation == "correctors.cbv":
        from astropy.table import Table
        from astropy.time import Time
        from lightkurve.correctors.cbvcorrector import KeplerCotrendingBasisVectors
        cbvs = []
        for cbv in data["cbvs"]:
            columns = {f"VECTOR_{index}": numeric(values) for index, values in cbv["vectors"].items()}
            columns["CADENCENO"] = numeric(cbv["cadenceno"])
            table = Table(columns, meta={"CBV_TYPE": cbv["cbvType"], "MISSION": data["mission"]})
            cbvs.append(KeplerCotrendingBasisVectors(data=table, time=Time(numeric(cbv["time"]), format=lc.time.format, scale=lc.time.scale)))
        solver = options.pop("solver", "gaussian_prior")
        if solver != "gaussian_prior":
            raise ValueError(f"Unsupported native CBV benchmark solver: {solver}")
        def run_cbv():
            corrector = lk.correctors.CBVCorrector(lc, do_not_load_cbvs=True)
            corrector.cbvs = cbvs
            return corrector.correct_gaussian_prior(**options)
        return run_cbv, notes
    if operation == "lightcurve.flatten":
        translated = {"window_length": options.get("windowLength", 101), "polyorder": options.get("polyorder", 2),
                      "break_tolerance": options.get("breakTolerance", 5), "niters": options.get("iterations", 3),
                      "sigma": options.get("sigma", 3)}
        return lambda: lc.flatten(return_trend=validation, **translated), notes
    if operation == "lightcurve.fold":
        return lambda: lc.fold(period=options["period"], epoch_time=options.get("epoch")), notes
    if operation == "lightcurve.outliers":
        notes.append("Native LightCurve.remove_outliers returns a filtered LightCurve plus mask; TypeScript production API returns only the outlier mask.")
        return lambda: lc.remove_outliers(sigma=5, maxiters=5, return_mask=True), notes
    method = "bls" if operation == "periodogram.bls" else "lombscargle"
    if method == "bls":
        notes.append("Common trial-period grid generated inside timing; native Lightkurve uses Astropy BLS, TypeScript ports its fast likelihood search and reference ARM64 contracted multiply-add operations.")
        return lambda: lc.to_periodogram(method="bls", period=trial_periods(lc, options, "bls"), duration=options["durations"]), notes
    notes.append("Common trial-period grid generated inside timing; both providers use equal-weight amplitude normalization and fast low-rank NUFFT LS; FFT/reduction rounding may differ.")
    notes.append("Native fast LS requires ascending frequencies, so the shared period grid is reversed without changing its trial set.")
    return lambda: lc.to_periodogram(method="lombscargle", period=trial_periods(lc, options, "lomb-scargle")[::-1], normalization="amplitude", ls_method="fast"), notes


def encode_validation_values(values):
    import numpy as np
    result = []
    for value in np.asarray(values).reshape(-1):
        value = float(value)
        if math.isnan(value):
            result.append("NaN")
        elif math.isinf(value):
            result.append("+Infinity" if value > 0 else "-Infinity")
        elif value == 0 and math.copysign(1, value) < 0:
            result.append("-0")
        else:
            result.append(value)
    return result


def canonical_output(operation, output):
    """Scientific columns only; column names/units agree with the TypeScript adapter."""
    import numpy as np
    fields = {}
    def column(name, values):
        fields[name] = encode_validation_values(values.value if hasattr(values, "value") else values)
    if operation == "workflow.transit":
        for name, values in native_transit_columns(output).items():
            column(name, values)
    elif operation == "lightcurve.bin":
        for name, values in native_bin_columns(output["folded"], output["binned"]).items():
            column(name, values)
    elif operation == "lightcurve.outliers":
        column("mask", output[1])
    elif operation.startswith("periodogram."):
        order = np.argsort(output.period.value, kind="stable")
        column("period", output.period[order])
        column("power", output.power[order])
        if operation == "periodogram.bls":
            column("transitTime", output.transit_time[order])
            column("duration", output.duration[order])
    elif operation == "photometry.prf":
        # Upstream TPFModel.fit returns flux only. Missing uncertainties stay explicit.
        column("flux", output)
    else:
        if operation == "lightcurve.flatten":
            output, trend = output
            column("trend", trend.flux)
        column("flux", output.flux)
        column("fluxError", output.flux_err)
        if operation == "photometry.sap":
            column("centroidCol", output.centroid_col)
            column("centroidRow", output.centroid_row)
        if operation == "lightcurve.fold":
            column("time", output.time)
            column("originalTime", output.time_original)
            column("sourceIndices", output["source_index"])
            column("period", output.meta["PERIOD"])
            column("epoch", output.meta["EPOCH_TIME"])
    return {"schemaVersion": 1, "fields": fields}


def summarize_output(output, data):
    import numpy as np
    if isinstance(output, dict) and "binned" in output:
        output = output["binned"]
    if isinstance(output, tuple):
        output, mask = output
        if len(mask) == 0 or len(output) == 0:
            raise ValueError("Outlier benchmark produced an empty result.")
        return {"samples": len(mask), "rejected": int(np.count_nonzero(mask)), "retained": len(output)}
    if hasattr(output, "power"):
        power = np.asarray(output.power.value)
        finite = int(np.isfinite(power).sum())
        if power.size == 0 or finite == 0:
            raise ValueError("Periodogram benchmark returned no finite power values.")
        return {"samples": len(data["time"]["values"]), "trialCount": len(power), "finitePower": finite}
    values = np.asarray(output.flux.value if hasattr(output, "flux") else output)
    finite = int(np.isfinite(values).sum())
    if values.size == 0 or finite == 0:
        raise ValueError("Light curve benchmark returned no finite flux values.")
    return {"samples": int(values.size), "finiteFlux": finite}


def implementation_metadata():
    import hashlib
    import inspect
    import importlib.metadata
    import io
    import numpy as np
    import lightkurve as lk
    from lightkurve.periodogram import Periodogram
    from lightkurve.correctors import PLDCorrector, SFFCorrector, CBVCorrector
    from lightkurve.prf import KeplerPRF, TPFModel
    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        np.show_config()
    source_files = {"provider": Path(__file__), "timing": Path(__file__).with_name("benchmark_timing.py"),
                    "transitComposition": Path(__file__).with_name("transit_reference.py")}
    for name, obj in [("lightcurve", lk.LightCurve), ("targetpixelfile", lk.KeplerTargetPixelFile),
                      ("periodogram", Periodogram), ("pld", PLDCorrector),
                      ("sff", SFFCorrector), ("cbv", CBVCorrector),
                      ("prfmodel", KeplerPRF), ("tpfmodel", TPFModel)]:
        source_files[name] = Path(inspect.getfile(obj))
    return {"numpyConfiguration": config.getvalue(),
            "oktopus": importlib.metadata.version("oktopus"),
            "autograd": importlib.metadata.version("autograd"),
            "sourceHashes": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in source_files.items()}}


def respond(request):
    import numpy as np
    import scipy
    import astropy
    import lightkurve as lk
    case = request.get("case", {})
    provider = {"id": "lightkurve", "version": lk.__version__, "runtime": f"CPython {platform.python_version()}"}
    result = {"schemaVersion": 1, "provider": provider, "caseId": case.get("id", "unknown")}
    if request.get("schemaVersion") != 1:
        raise ValueError("Unsupported benchmark request schemaVersion.")
    if case.get("operation") not in OPERATIONS:
        return {**result, "status": "unsupported", "reason": f"Unsupported operation: {case.get('operation')}"}
    started = time.perf_counter_ns()
    data = json.loads(Path(request["datasetPath"]).read_text())
    if data.get("schemaVersion") != 1 or data.get("id") != case.get("datasetId"):
        raise ValueError("Dataset identity/schema does not match benchmark request.")
    np.random.seed(int(case.get("options", {}).get("random_seed", 42)))
    callable_, notes = prepare_callable(data, case)
    setup_ms = (time.perf_counter_ns() - started) / 1_000_000
    timing = measure_benchmark(callable_, request)
    output = timing.pop("lastOutput")
    try:
        # Reset RNG and reload input so warmup/batch counts cannot affect validation.
        np.random.seed(int(case.get("options", {}).get("random_seed", 42)))
        fresh_data = json.loads(Path(request["datasetPath"]).read_text())
        validation_callable, _ = prepare_callable(fresh_data, case, validation=True)
        validation = {"validationOutput": canonical_output(case["operation"], validation_callable())}
    except Exception as error:
        validation = {"validationError": f"{type(error).__name__}: {error}"}
    return {**result, "status": "ok", "setupMs": setup_ms, **timing,
            "output": summarize_output(output, data), "notes": notes, **validation,
            "runtimeMetadata": {**implementation_metadata(), "numpy": np.__version__, "scipy": scipy.__version__, "astropy": astropy.__version__,
                                "threads": {key: os.environ.get(key) for key in ["VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]}}}


def main():
    case_id = "unknown"
    try:
        request = json.load(sys.stdin)
        case_id = request.get("case", {}).get("id", "unknown")
        with contextlib.redirect_stdout(sys.stderr):
            result = respond(request)
    except Exception as error:
        result = {"schemaVersion": 1, "provider": {"id": "lightkurve", "version": "unknown", "runtime": f"CPython {platform.python_version()}"},
                  "caseId": case_id, "status": "error", "error": f"{type(error).__name__}: {error}"}
    sys.stdout.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
