"""Native tutorial composition and scientific columns; no TypeScript reference arrays."""


def run_native_transit(lc, options):
    import astropy.units as u
    import numpy as np
    flat = lc.flatten(window_length=options["windowLength"])
    mask = np.ones(len(flat), dtype=bool)
    for start, end in options["excludeTimeRanges"]:
        mask &= (flat.time.value < start) | (flat.time.value > end)
    masked = flat[mask]
    clipped = masked.remove_outliers(sigma=options["outlierSigma"])
    folded = clipped.fold(period=options["period"], epoch_time=options["epoch"])
    return {"flattened": flat, "masked": masked, "clipped": clipped, "folded": folded,
            "binned": folded.bin(time_bin_size=options["binSize"] * u.day)}


def native_bin_columns(folded, binned):
    """Recover lineage through Astropy's actual grouping, including start precedence.

    Averaged source indices are never used as cadence identity. The separate
    TimeSeries carries only identity so the collector observes exact groups.
    """
    import astropy.units as u
    import numpy as np
    from astropy.timeseries import TimeSeries, aggregate_downsample
    groups = []
    def collect(values):
        groups.append(np.asarray(values).astype(np.uint32))
        return len(values)
    source = TimeSeries(time=folded.time, data={"source": folded["source_index"]})
    source.primary_key = ("time",)
    grouped = aggregate_downsample(source, time_bin_start=binned.time_bin_start,
                                   time_bin_size=binned.time_bin_size, aggregate_func=collect)
    counts = np.ma.filled(grouped["source"], 0).astype(np.uint32)
    members = np.concatenate(groups) if groups else np.empty(0, dtype=np.uint32)
    return {
        "time": binned.time, "flux": binned.flux, "fluxError": binned.flux_err,
        "counts": counts, "memberOffsets": np.r_[0, np.cumsum(counts)],
        "memberSourceIndices": members,
        "binStart": [folded.time[0].to_value(u.day)],
        "binSize": [binned.time_bin_size[0].to_value(u.day)],
    }


def native_transit_columns(output):
    fields = {}
    for stage in ("flattened", "masked", "clipped", "folded"):
        curve = output[stage]
        for name, values in {"time": curve.time, "flux": curve.flux, "fluxError": curve.flux_err,
                             "sourceIndices": curve["source_index"]}.items():
            fields[f"{stage}.{name}"] = values
    fields["folded.originalTime"] = output["folded"].time_original
    fields["period"] = output["folded"].meta["PERIOD"]
    fields["epoch"] = output["folded"].meta["EPOCH_TIME"]
    fields.update({f"binned.{name}": values for name, values in native_bin_columns(output["folded"], output["binned"]).items()})
    return fields
