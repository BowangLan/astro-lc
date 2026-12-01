"""Small cache-independent workload; FAST_ANYTHING_DISABLE=1 selects the Python reference."""
from bin_core import bin_lightcurve_core, fold_lightcurve_core


def main():
    time = [i / 720 for i in range(4096)]
    flux = [1.0 + (i % 17) * 1e-5 for i in range(len(time))]
    folded = fold_lightcurve_core(time, flux, [0.0001] * len(time), list(range(len(time))), 2.0, 0.0)
    output = bin_lightcurve_core(folded["time"], folded["flux"], folded["fluxError"], folded["sourceIndices"], 5 / 1440)
    assert sum(output["counts"]) == len(time)
    print(f"bin workload ok: {len(output['flux'])} bins, {len(time)} source cadences")


if __name__ == "__main__":
    main()
