# Folded Flux UI Audit

The audit evaluated the Folded Flux window for experienced light-curve analysts using a compact scientific workspace.

1. **Inventory the interface.** Read the window, shared chart, and window frame implementations. Include controls, metadata, plot marks, tooltips, keyboard interactions, and loading, empty, and error states.
2. **Trace the data.** Distinguish session settings in `StudioDataset.analysis` from derived `FoldedFlux` values and shared selection in `StudioState.cadenceIndex`. Check that labels match the actual processing and units.
3. **Review independently.** Three subagents assessed compactness, scientific interpretation, and expert interaction/accessibility. Each classified elements as keep, change, move, or remove and explained why.
4. **Resolve disagreements.** Combine the reviews into an element-by-element decision table. Prioritize scientific meaning and useful inspection over redundant text. For example, two reviewers recommended removing Line mode; the third proposed retaining a labeled alternative. The adopted decision removes it because the implementation connected individual phase-sorted measurements rather than a model or binned curve.
5. **Apply and verify.** After approval, implement the decisions, update the user guide, and run relevant regression tests and project checks. Preserve essential context while moving secondary details into disclosure.

The resulting design keeps scatter points, period/source/processing context, numeric axes, and linked cadence inspection. It removes duplicate instructions and the selected-cadence vertical line, reveals reset only when needed, and separates waiting statuses from errors.

This audit was based on source inspection, not browser observation or usability testing.
