# Periodogram UI Audit

Applied the [Folded Flux audit process](folded-flux-ui-audit.md) to the Periodogram window and its Settings dialog for experienced light-curve analysts using a compact scientific workspace. Three independent subagents reviewed compactness, scientific interpretation, and interaction/accessibility. Their decisions were synthesized and implemented from source inspection; browser usability was not assessed.

Here, `settings` refers to session-only `StudioDataset.analysis`, and `result` refers to derived `snapshot.result` (`PeriodSearchResult`). A concurrent change replaced the independent Source selector with the visibility-derived active-layer header shared with Pixels. This audit preserves that change: `usePeriodAnalysis().activeLayer` comes from `useActiveLayer().layer`, rather than a saved analysis source field.

| UI element                                         | Decision           | Applied treatment                                                                                                          |
| -------------------------------------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| Window frame, separator, title                     | Keep               | Preserve the labeled analysis region.                                                                                      |
| Active-layer name, color key, and hover title      | Keep               | Preserve the shared header using `activeLayer.label` and `activeLayer.color`.                                              |
| No-visible-layers header state                     | Keep               | Preserve guidance when `visibleLayerCount` is zero.                                                                        |
| Original Source selector/options                   | Superseded         | Preserve the concurrent shared-active-layer change; do not reintroduce a second source choice.                             |
| Header Scatter/Line selector                       | Move               | Put the preference in Settings → Advanced Search and Display.                                                              |
| Line representation                                | Keep               | Connect sampled `result.power` across ordered `result.period` trials.                                                      |
| Scatter representation                             | Keep               | Retain individual-trial inspection as a secondary display option.                                                          |
| Settings icon button                               | Change             | Add a visible Settings label and accessible Periodogram Settings name.                                                     |
| Method and flatten summary                         | Keep, shorten      | Show `settings.search.method` and Flattened flux/Source flux.                                                              |
| Outlier-removal caption                            | Change             | Say Outlier clipping on: `dataset.outlierLayers.has(source.id)` records enablement, not an actual rejection count.         |
| Maximum-power period and amber key                 | Keep, compact      | Show six significant digits from `result.period[result.bestIndex]`; full value goes in Search Details.                     |
| Manual period and pink key                         | Keep conditionally | Show `result.period[index]` when `settings.selectedIndex` is explicit and differs from the maximum.                        |
| Maximum/selected vertical markers and points       | Keep, deduplicate  | Retain meaningful period-hypothesis markers; combine the marker and label when the manual trial equals `result.bestIndex`. |
| Marker tooltips                                    | Keep               | Retain named period/power inspection.                                                                                      |
| Plot click selection                               | Keep               | Select a trial and update Folded Flux.                                                                                     |
| Axes, units, ticks, gridlines                      | Keep               | Preserve Period (days) and method-specific BLS/LS power scales.                                                            |
| Hover/active readout                               | Change             | Distinguish Hover, Selected period, and automatic Maximum power.                                                           |
| Focus, accessible chart name, keyboard feedback    | Keep               | Preserve non-pointer inspection and restrained live announcements.                                                         |
| Arrow/Home/End navigation and focus instructions   | Keep, clarify      | Explain that navigation steps through tested periods.                                                                      |
| Trial/sample counts                                | Move               | Put `result.period.length` and `result.curve.time.length` inside Search Details; label the latter Retained Samples.        |
| Weighting summary                                  | Change             | Keep Uncertainty weighted/Equal weights visible from `result.weighting`.                                                   |
| Joined warnings paragraph                          | Change             | Render `result.warnings[]` as separate entries in Search Details.                                                          |
| Loading spinner/calculating text                   | Keep conditionally | Preserve normal pending status.                                                                                            |
| Waiting-source status                              | Keep conditionally | Preserve a normal status rather than an error alert.                                                                       |
| Empty and failure messages                         | Keep               | Preserve prerequisites and recovery through Settings or Light Curve layer visibility.                                      |
| Internal scrolling                                 | Keep               | Support constrained workspace heights.                                                                                     |
| Dialog title and description                       | Keep, shorten      | Explain that settings search/fold the active layer without changing source measurements.                                   |
| Method selector and both options                   | Keep               | Control `settings.search.method`.                                                                                          |
| Flatten checkbox                                   | Keep               | Control `settings.search.flatten`.                                                                                         |
| Flatten-window input                               | Change             | Show and validate only when draft flattening is enabled; otherwise preserve `settings.search.windowLength`.                |
| Exclude-flagged checkbox                           | Keep               | Preserve explicit analysis policy in `settings.hideFlagged`.                                                               |
| Period bounds and Automatic placeholders           | Keep               | Group the range; validate positive bounds and maximum greater than minimum.                                                |
| Frequency-factor input                             | Move               | Put grid density under Advanced Search and Display.                                                                        |
| Frequency-factor help/default reset                | Change             | Keep smaller-means-more-trials help; use draft state and announce method resets to BLS 10 or LS 1.                         |
| BLS duration input                                 | Change             | Show and validate only for BLS; preserve `settings.search.durations` for LS.                                               |
| Mixed BLS/LS helper prose                          | Change             | Show applicable method help; move implementation details into the advanced disclosure.                                     |
| Search-limit paragraph                             | Move               | Keep numeric limits and recovery guidance in the advanced disclosure.                                                      |
| Generic validation error                           | Change             | Associate specific errors with fields, reveal advanced fields when invalid, and focus the first invalid input.             |
| Apply Settings                                     | Keep               | Commit drafts explicitly. Display-only edits preserve the `settings.search` reference and manual candidate.                |
| Close, Escape/backdrop dismissal, dialog scrolling | Keep               | Preserve exits and constrained-height access. Closing discards drafts and validation errors.                               |

Added a conditional **Use Max Power** action where period selection occurs, with Escape performing the same reset; compact quality-policy information from `settings.hideFlagged`; full candidate periods and actual tested bounds in Search Details; and an explicit Cancel action in Settings.

The main placement disagreement was whether Scatter/Line should remain in the header. It was retained inside Settings to reduce permanent controls. Scientific review also corrected proposed outlier wording: an enabled clipping policy must not claim that samples were removed. Search algorithms and method-default behavior were preserved. Regression coverage checks inactive-field preservation, applicable-field validation, automatic bounds, and display-only edits retaining manual selection.
