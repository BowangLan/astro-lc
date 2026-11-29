# Early Lightkurve investigation notes

This is a historical explanation of the first fixes, not a current result
report. [Final exact-array results](lightkurve-parity-closure.md) and the
[evidence map](lightkurve-evidence.md) are authoritative. The original longer
notes and superseded intermediate reports are indexed in the local
[investigation archive](lightkurve-investigation-archive.json).

## What the first round established

The original workflow baseline had `counts.exact=46`, all SAP. The first fixes
made all 346 native-array SAP cases exact, but PLD and SFF still differed. It
was initially tempting to attribute those differences to a native backend.
That explanation was incomplete: later work reconstructed the relevant
floating-point operations, regression solve, and SVD, removing the remaining
numerical mismatches in the declared workflow grid.

The investigation separated the actual Create Layer worker from its numerical
libraries. The worker preserves frontend FITS and SAP-to-SFF dtype transitions;
the algorithm target retains native float32/float64 constructors. The final
frontend-input control additionally reproduces each worker result. These are
separate execution boundaries, rather than two tolerances for the same test.

## Initial defects that remain relevant

- SAP aperture sums, means, medians, uncertainty quadrature, threshold images,
  and moment centroids needed their source-dtype and native reduction order.
  Quadratic fits also needed native patch filling and coefficient constants.
- PLD required the actual seeded fbpca projection and power iterations instead
  of a full-SVD substitute. Source-dtype variance, coefficient priors, and
  independently rounded normal-matrix entries also mattered. A valid LU fit
  must not be rejected solely because Cholesky cannot factor the rounded
  matrix.
- SFF normalization, priors, and final raw-mean scaling had to be computed in
  the native order, including normalization before invalid centroids are
  removed. Arclength uses square/add/sqrt rather than differently rounded
  `Math.hypot()` operations.
- Native spline construction does not silently raise small knot counts or
  downgrade the requested cubic degree. Invalid configurations are rejected.
  Raw and normalized uncertainty validation must run at the same stage as
  Lightkurve.
- The old Gaussian optimizer could choose a very broad, incorrect histogram
  solution and change thruster windows. The MINPACK LMDER reconstruction keeps
  native QR/trust-region updates, stopping rules, evaluation limits, and
  Astropy bounds. Histogram steps, bin boundaries, and density arithmetic
  also preserve native rounding.

The current centroid, FMA, regression, and PCA receipts test these operations
and the later numerical fixes independently. The final report compares the
actual returned flux arrays; neither an exact upstream stage nor a small
residual is treated as a final-array pass.

## Test and frontend scope

The short-span layer-worker test uses a valid 0.5-day spline timescale instead
of its previously invalid 1.5-day setting. The SFF test that expected a silent
spline fallback now expects the native rejection. These tests preserve the
intended success/failure contract rather than weakening flux assertions.

Frontend dtype widening, the original-cadence SFF output contract, and the
worker's no-finite-flux guard remain unchanged. They are separately verified
skips in the final ledger. Covariance and Monte Carlo uncertainty sampling
remain outside the global exact-flux acceptance claim.

Use the [current harness guide](../scripts/lightkurve-parity/README.md) for
reproduction. It supersedes the old intermediate-stage command sequences.
