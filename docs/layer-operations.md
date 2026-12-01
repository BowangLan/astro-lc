# Layer Operations

## What Are Layer Operations?

Layer operations process a layer's existing light curve. They can select samples, transform flux, or change the time representation. They correspond to methods on Lightkurve's `LightCurve` object, such as `remove_outliers()`, `flatten()`, `normalize()`, `fold()`, and `bin()`. The [LightCurve reference](https://lightkurve.github.io/lightkurve/reference/lightcurve.html) describes that method family; only operations listed below are currently supported in the studio.

Extraction settings determine how the base curve is produced: `LightCurveLayer.config` selects SAP, PLD, or SFF and configures that method. Layer operations act on the resulting curve. Visibility, color, and zoom are display controls. An operation can be enabled from the same layer menu without becoming an extraction parameter or a rendering choice.

## Supported Operations

| Operation                           | Purpose                                                                   | Lightkurve equivalent          |
| ----------------------------------- | ------------------------------------------------------------------------- | ------------------------------ |
| [Remove Outliers](#remove-outliers) | Exclude statistically extreme flux samples from a layer's displayed curve | `LightCurve.remove_outliers()` |

### Remove Outliers

#### Purpose

Remove unusually high or low flux samples using iterative sigma clipping. This is useful for inspecting a curve without extreme measurements dominating the plot. The decision uses flux statistics, independently of pipeline quality flags.

#### Usage

Open a source, diagnostic pixel, or custom layer's **…** menu and enable **Remove Outliers**. It activates that layer and recomputes Periodogram and Folded Flux from its processed input, while comparison curves can remain visible. Disable it to restore the unclipped curve. The temporary aperture-preview layer has no toggle.

The setting remains enabled when switching between open datasets. It is retained in session memory while its dataset is open and is lost when that dataset is closed or the page reloads.

#### Parameters

Only the enabled/disabled flag is configurable in the UI. The algorithm uses these fixed settings:

| Parameter                  | Current value                                          |
| -------------------------- | ------------------------------------------------------ |
| Center                     | Median of retained flux samples                        |
| Spread                     | Population standard deviation of retained flux samples |
| Lower and upper thresholds | 5σ, symmetric around the median                        |
| Maximum iterations         | 5; stops earlier if no additional samples are rejected |

#### Behavior and Result

Each iteration recomputes the center and spread from retained samples, then rejects samples strictly outside the clipping limits. Nonfinite flux samples are omitted before clipping. Clipping uses the layer's full eligible curve, rather than only the currently zoomed time range.

The resulting curve omits rejected points. Its derived `points[].index` values preserve the original `observation.time` indices; `points[].time` and `points[].flux` remain aligned. For pixel inspection, `observation.pixelFrames.cadenceRows[points[i].index]` maps a displayed point back to its original FITS row.

**Flux Distribution** follows `StudioDataset.activeLayerId`, including custom and diagnostic pixel layers. It uses the same `LayerSnapshot.data.processed` samples as the main chart and period-input adapter.

The operation derives a rejection mask and plotted points. It does not replace `observation.series[].flux`, `observation.series[].fluxError`, or cached `LayerCurveState.flux` and `LayerCurveState.fluxError`. **Save FITS** saves the original `StudioDataset.file`.

#### Limitations

- Statistical extremes can be real transits, flares, or other astronomical signals. Inspect the clipped curve before interpreting it.
- The UI does not expose separate lower/upper thresholds, alternative center/spread estimators, or other optional arguments supported by Lightkurve's method.
- Clipping also filters the chosen source for Periodogram and Folded Flux. Processed-data exports and arbitrary configurable operation chains are not available. Lightkurve's method returns a new filtered `LightCurve`.
- The setting is not persisted to IndexedDB or the FITS file.

#### Implementation Reference

- **Setting:** `StudioState.datasets[].outlierLayers` (`StudioDataset.outlierLayers`) stores enabled layer IDs: `source:<name>`, `pixel:<index>`, or `aperture:<id>`. Absence from the set means disabled. Applied source and diagnostic-pixel extraction configurations use `StudioDataset.layerOverrides.get(layerId).config`; clipping remains independent of extraction configurations.
- **Algorithm:** `outlierMask()` in [remove-outliers.ts](../apps/web/src/lib/lightcurve/outliers/remove-outliers.ts) returns a derived `Uint8Array`; a nonzero entry means rejected. It leaves its input flux unchanged.
- **Integration:** `readLayerCadences()` in [layer-cadences.ts](../apps/web/src/features/studio/model/layer-cadences.ts) selects finite time/flux, applies quality filtering, and performs optional clipping. `processLayerFlux()` in [layer-snapshot.ts](../apps/web/src/features/studio/model/layer-snapshot.ts) runs that selection once, deriving both `LayerSnapshot.data.processed.curve` and `.points`. [flux-charts.tsx](../apps/web/src/features/studio/components/flux-charts.tsx) supplies the toggle and projects the published snapshot for plotting and histograms; it does not select or clip cadences again.
- **Tests:** [remove-outliers.test.ts](../apps/web/tests/remove-outliers.test.ts) checks iterative rejection, edge cases, reference masks, quality-filter order, and source cadence identity. [outlier-reference.json](../apps/web/tests/fixtures/outlier-reference.json) records the Astropy reference version and expected masks.
- **Upstream counterpart:** `LightCurve.remove_outliers()` in the [reference Lightkurve source](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py).

## Combining Operations

### Execution Order

Remove Outliers is the per-layer operation. Periodogram and Folded Flux additionally support flattening as a shared analysis setting, enabled by default. The studio has no arbitrary configurable operation chain or reordering UI.

The current evaluation order is:

1. Apply the quality filter when **Hide Flagged Cadences** is enabled.
2. Omit nonfinite flux samples.
3. Apply **Remove Outliers** if enabled for that layer.
4. Apply **Normalize Flux** for display if enabled.

### Interactions With Filters and Display Controls

**Hide Flagged Cadences** defaults to `observation.quality.flags[i] === 0`. When `StudioDataset.analysis.qualityBitmask` is configured, it retains samples where `(observation.quality.flags[i] & qualityBitmask) === 0`. **Remove Outliers** uses the flux statistics of the remaining samples. Changing the quality selection can therefore change the computed clipping mask. `StudioDataset.analysis.hideFlagged` saves the shared quality policy edited by the main chart and Periodogram Settings. `StudioStore` schedules recalculation when that policy, the active layer’s clipping setting, or its committed extraction input changes.

PLD/SFF's `LightCurveLayer.config.sigma` and `LightCurveLayer.config.niters` control clipping during the correction fit, before this layer operation. They are independent of the fixed thresholds and iteration limit used by Remove Outliers.

**Normalize Flux** divides each displayed curve by its retained samples' median after clipping. This is currently a display control, rather than a recorded `LightCurve.normalize()` operation. Zooming and layer visibility do not change the samples used to calculate the clipping mask.

### Matching a post-flatten workflow

**Fold Settings** adds a shared analysis stage after the layer input:
flatten → exclude time ranges → clip at configurable sigma. Applying
post-flatten clipping removes the active layer ID from
`StudioDataset.outlierLayers`, avoiding the earlier fixed 5σ clipping.
`StudioDataset.analysis.search.excludeTimeRanges` and `.outlierSigma` own
these settings; they do not mutate the FITS data or extraction output.
Optional `.customEpoch` and `.binMinutes` control folding and averaging.
See [Studio guide](studio-guide.md#periodogram-and-folded-flux) for the
Pi Mensae tutorial preset and binned-chart behavior.
