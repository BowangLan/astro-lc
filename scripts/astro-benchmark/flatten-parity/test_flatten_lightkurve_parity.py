"""Fresh Lightkurve differential tests for the native Rust flatten operation.

No expected outputs are recorded or supplied to production. Downloads require
--download; normal tests are offline and a compiled native binary is mandatory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from functools import cache
import inspect
from unittest.mock import patch
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
import warnings

import astropy
from astropy.io import fits
import lightkurve as lk
import numpy as np
import scipy
from scipy.signal import savgol_coeffs
import lightkurve.lightcurve as native_lightcurve

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from prepare_data import ROOT, acquire, digest, vector

CACHE = ROOT / '.cache/astro-benchmark/operation-parity'
BINARY = Path(os.environ.get('ASTRO_FLATTEN_BINARY', str(ROOT / 'target/release/astro-benchmark-rust')))
TRACE_BINARY = Path(os.environ.get('ASTRO_FLATTEN_TRACE_BINARY', str(ROOT / '.cache/flatten-parity-trace-target/release/astro-flatten-parity-trace')))
PRODUCTS = [p for p in json.loads((ROOT / 'scripts/lightkurve-parity/products.json').read_text())['products']
            if p['id'] in {'kepler-lc', 'k2-lc', 'tess-lc'}]
BACKEND = "portable"
EVIDENCE = []
RTOL, ATOL = 1e-11, 1e-12


def invoke(data, options):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'input.json'
        path.write_text(json.dumps(data, allow_nan=False))
        request = {'schemaVersion': 1, 'case': {'id': 'flatten-held-out', 'datasetId': 'held-out',
                   'operation': 'lightcurve.flatten', 'options': options}, 'datasetPath': str(path),
                   'warmup': 0, 'samples': 1, 'minSampleMs': 0, 'maxBatchIterations': 1}
        result = subprocess.run([str(BINARY)], input=json.dumps(request), text=True,
                                capture_output=True, check=False, timeout=60, cwd=ROOT)
    response = json.loads(result.stdout)
    if result.returncode and response.get('status') != 'error':
        result.check_returncode()
    return response


def dataset(time, flux, error):
    data = {'id': 'held-out', 'kind': 'lightcurve', 'time': vector(time), 'flux': vector(flux),
            'sourceIndices': {'dtype': 'uint32', 'values': list(range(len(time)))}}
    if error is not None:
        data['fluxError'] = vector(error)
    return data


@cache
def coefficient_error(window, order):
    """L1 operator-distance from SciPy coefficients to an 80-digit projection.

    This input-independent coefficient bound is not fitted to output residuals.
    |(c_native-c_exact) dot flux| <= ||c_native-c_exact||_1 max(abs(flux)).
    It exposes conditioning of the unscaled Vandermonde solve explicitly.
    """
    with localcontext() as context:
        context.prec = 80
        half = window // 2
        x = [Decimal(i) for i in range(-half, half + 1)]
        powers = [[v ** j if j else Decimal(1) for v in x] for j in range(2 * order + 1)]
        a = [[sum(powers[j + k]) for k in range(order + 1)] + [Decimal(j == 0)] for j in range(order + 1)]
        for j in range(order + 1):
            pivot = max(range(j, order + 1), key=lambda row: abs(a[row][j]))
            a[j], a[pivot] = a[pivot], a[j]
            divisor = a[j][j]
            a[j] = [v / divisor for v in a[j]]
            for row in range(order + 1):
                if row != j:
                    factor = a[row][j]
                    a[row] = [v - factor * q for v, q in zip(a[row], a[j])]
        exact = [sum(a[j][-1] * powers[j][i] for j in range(order + 1)) for i in range(window)]
        native = savgol_coeffs(window, order)
        return float(sum(abs(Decimal(float(v)) - e) for v, e in zip(native, exact)))


def observe_reference(time, flux, error, kwargs):
    trace, amplification = [], []
    original = native_lightcurve.interp1d
    def observe(x, y, *args, **options):
        state = inspect.currentframe().f_back.f_locals
        rows = np.flatnonzero(state['mask'])
        trace.append({'rows': rows.tolist(),
                      'segments': [[int(lo), int(hi)] for lo, hi in zip(state['low'], state['high'])],
                      'anchors': rows[np.asarray(state['mask1'], dtype=bool)].tolist()})
        x = np.asarray(x)
        if len(x) > 1 and np.all(np.diff(x) > 0):
            right = np.clip(np.searchsorted(x, time), 1, len(x) - 1)
            fraction = (time - x[right - 1]) / (x[right] - x[right - 1])
            amplification.append(np.abs(fraction) + np.abs(1 - fraction))
        else:
            amplification.append(np.full(len(time), np.nan))
        return original(x, y, *args, **options)
    with patch.object(native_lightcurve, 'interp1d', observe), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        reference, trend = lk.LightCurve(time=time, flux=flux, flux_err=error, time_format='bkjd').flatten(
            return_trend=True, **kwargs)
    return reference, trend, trace, amplification


class LightkurveFlattenParityTests(unittest.TestCase):
    def compare(self, time, flux, error, options, label, expect_internal_roundoff_difference=False):
        time, flux = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
        error = None if error is None else np.asarray(error, dtype=float)
        data = dataset(time, flux, error)
        reference_kwargs = {'window_length': options.get('windowLength', 101),
                            'polyorder': options.get('polyorder', 2),
                            'break_tolerance': options.get('breakTolerance', 5),
                            'niters': options.get('iterations', 3), 'sigma': options.get('sigma', 3)}
        reference, trend, native_trace, amplification = observe_reference(time, flux, error, reference_kwargs)
        traced = subprocess.run([str(TRACE_BINARY)], input=json.dumps({'dataset': data, 'options': options}, allow_nan=False),
                                text=True, capture_output=True, check=True, timeout=60, cwd=ROOT)
        traced = json.loads(traced.stdout)
        self.assertEqual(traced['status'], 'ok', traced)
        rust_trace = traced['trace']['iterations']
        self.assertTrue(rust_trace)
        self.assertLessEqual(len(rust_trace), len(native_trace))
        trace_differences = [i for i, iteration in enumerate(native_trace)
                             if rust_trace[min(i, len(rust_trace) - 1)] != iteration]
        portable_roundoff_counterexample = expect_internal_roundoff_difference and BACKEND == 'portable'
        if portable_roundoff_counterexample:
            self.assertTrue(trace_differences, 'Known constant-curve roundoff counterexample changed; re-audit it')
            self.assertEqual(float(np.std(flux)), 0.)
        else:
            self.assertEqual(trace_differences, [], 'Exact fit membership differs')
        response = invoke(data, options)
        self.assertEqual(response['status'], 'ok', response)
        self.assertNotIn('validationError', response)
        suffix = '+portable' if BACKEND == 'portable' else '+apple-accelerate-newlapack-ilp64'
        self.assertTrue(response['provider']['version'].endswith(suffix), response['provider'])
        self.assertEqual(traced['backend'], BACKEND, 'Trace binary must use the selected provider feature')
        actual = response['validationOutput']['fields']
        self.assertEqual(set(actual), {'flux', 'fluxError', 'trend'})
        fields = {}
        window, order = reference_kwargs['window_length'], reference_kwargs['polyorder']
        # Only the new large-window/high-order domain receives an operator
        # conditioning budget. Historical window101/301 order2 bounds remain.
        coeff_bound = coefficient_error(window, order) if (window > 301 or order >= 4) and not expect_internal_roundoff_difference else 0.
        amplitude = float(np.nanmax(np.abs(flux)))
        trend_bound = coeff_bound * amplitude * amplification[len(rust_trace) - 1]
        for name, expected in {'flux': reference.flux.value, 'fluxError': reference.flux_err.value,
                               'trend': trend.flux.value}.items():
            left = np.asarray(actual[name], dtype=float)
            np.testing.assert_array_equal(left, np.asarray(traced['fields'][name], dtype=float))
            np.testing.assert_array_equal(np.isnan(left), np.isnan(expected), err_msg=name)
            np.testing.assert_array_equal(np.isposinf(left), np.isposinf(expected), err_msg=name)
            np.testing.assert_array_equal(np.isneginf(left), np.isneginf(expected), err_msg=name)
            finite = np.isfinite(left) & np.isfinite(expected)
            delta = np.abs(left[finite] - expected[finite])
            strict = ATOL + RTOL * np.abs(expected[finite])
            if name == 'trend':
                extra = trend_bound[finite]
            else:
                numerator = flux if name == 'flux' else np.full(len(time), np.nan) if error is None else error
                extra = np.abs(numerator[finite]) * trend_bound[finite] / np.abs(
                    np.asarray(actual['trend'], dtype=float)[finite] * trend.flux.value[finite])
            bound = strict + extra
            self.assertTrue(np.all(delta <= bound), f'{name}: max residual/bound={np.max(delta / bound, initial=0)}')
            fields[name] = {'length': len(left), 'status': 'within-derived-budget',
                            'maxAbsDifference': float(delta.max(initial=0)),
                            'strictBudgetExceededCount': int(np.sum(delta > strict)),
                            'maxScaledDifference': float(np.max(delta / bound, initial=0)),
                            'maxAllowedAbsoluteDifference': float(bound.max(initial=0))}
        EVIDENCE.append({'label': label, 'inputRows': len(time),
                         'inputSha256': hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                         'options': options, 'fitMembership': 'constant-roundoff-counterexample' if portable_roundoff_counterexample else 'exact',
                         'internalTraceDifferenceIterations': trace_differences, 'fitIterationsCompared': len(native_trace),
                         'coefficientOperatorL1Error': coeff_bound, 'fields': fields})

    def test_full_real_mission_curves(self):
        settings = [(31, 0, 1, 2., 5.), (51, 1, 2, 3., None), (101, 2, 3, 3., 5.),
                    (301, 3, 3, 4., 5.), (51, 4, 2, 3., 10.), (31, 5, 3, 3., 5.),
                    (1001, 2, 3, 6., 5.)]
        for product in PRODUCTS:
            path, _ = acquire(CACHE, product, download=False)
            with fits.open(path, memmap=False) as hdul:
                table = hdul[1].data
                rows = np.flatnonzero(np.isfinite(table['TIME']))
                rows = rows[np.argsort(table['TIME'][rows], kind='stable')]
                for column in ('SAP_FLUX', 'PDCSAP_FLUX'):
                    for window, order, iterations, sigma, gap in settings:
                        options = {'windowLength': window, 'polyorder': order, 'iterations': iterations,
                                   'sigma': sigma, 'breakTolerance': gap}
                        with self.subTest(product=product['id'], column=column, options=options):
                            self.compare(table['TIME'][rows], table[column][rows], table[column + '_ERR'][rows], options,
                                         f"{product['id']}:{column}")

    def test_seeded_options_gaps_clipping_missingness_and_errors(self):
        rng = np.random.default_rng(20261202)
        for case in range(72):
            n = 240 + case
            time = np.cumsum(rng.uniform(.01, .03, n)) + [0., 1300., 2450.][case % 3]
            if case % 2:
                time[n // 2:] += 1.5
            flux = 1. + .01 * np.sin(np.arange(n) / 85.) + rng.normal(0., .001, n)
            flux[15] += .1
            flux[55:58] -= .02
            if case % 3 == 0:
                flux[22] = np.nan
            error = None if case % 4 == 0 else rng.uniform(.0005, .002, n)
            if error is not None and case % 3 == 0:
                error[30] = np.nan
            order = case % 6
            options = {'windowLength': [7, 31, 51, 101, 301, 1001][(case // 6) % 6],
                       'polyorder': order, 'iterations': [1, 2, 3, 5][case % 4],
                       'sigma': [2., 3., 5., 10.][(case // 4) % 4],
                       'breakTolerance': [None, 2., 5., 10.][case % 4]}
            with self.subTest(case=case, options=options):
                self.compare(time, flux, error, options, f'seeded:{case}')

    def test_full_window_order_domain_extremes(self):
        rng = np.random.default_rng(20261204)
        time = np.arange(1250, dtype=float) / 48
        flux = 1. + .01 * np.sin(time / 3.) + rng.normal(0., .001, len(time))
        for window in (3, 7, 31, 101, 301, 1001):
            for order in range(min(6, window)):
                options = {'windowLength': window, 'polyorder': order, 'iterations': 20, 'sigma': 10.}
                with self.subTest(options=options):
                    self.compare(time, flux, None, options, f'domain-extreme:{window}:{order}')

    def test_float32_source_values_follow_explicit_float64_contract(self):
        rng = np.random.default_rng(20261203)
        time = np.arange(300, dtype=float) / 48
        flux = (1000 + np.sin(time) + rng.normal(0, .1, len(time))).astype('>f4')
        error = np.full(len(time), .1, dtype='>f4')
        self.compare(time, flux, error, {'windowLength': 101, 'polyorder': 2}, 'float32-source-promoted')

    def test_boundary_adjacent_initial_clipping(self):
        time = np.arange(100, dtype=float)
        flux = np.full(100, 1.)
        flux[-1] = 3.
        boundary = float((flux[-1] - np.median(flux)) / np.std(flux))
        for sigma in (np.nextafter(boundary, 0.), boundary, np.nextafter(boundary, np.inf)):
            with self.subTest(sigma=sigma):
                self.compare(time, flux, None, {'windowLength': 101, 'sigma': sigma, 'iterations': 3},
                             f'threshold-adjacent:{sigma!r}')

    def test_empty_all_nan_and_invalid_option_rejection(self):
        for time, flux in (([], []), ([0., 1., 2.], [np.nan] * 3)):
            with self.subTest(time=time):
                with warnings.catch_warnings(), self.assertRaises((ValueError, IndexError)):
                    warnings.simplefilter('ignore', RuntimeWarning)
                    lk.LightCurve(time=time, flux=flux, time_format='bkjd').flatten()
                response = invoke(dataset(time, flux, None), {})
                self.assertEqual(response['status'], 'error')
        for options in ({'mask': [False] * 5}, {'mode': 'nearest'}, {'niters': 2},
                        {'windowLength': 2}, {'polyorder': 6}, {'iterations': 0}, {'sigma': 0}, {'breakTolerance': 0}):
            with self.subTest(options=options):
                response = invoke(dataset(np.arange(5.), [1., 2., 3., 4., 5.], None), options)
                self.assertEqual(response['status'], 'error')

    def test_short_segments_and_constant_nonzero_curves(self):
        for n in (2, 3, 5, 8, 20, 101):
            for constant in (False, True):
                time = np.arange(n, dtype=float) / 48
                flux = np.full(n, 3.) if constant else 3. + .01 * np.sin(np.arange(n))
                options = {'windowLength': 101, 'polyorder': 2, 'iterations': 3}
                with self.subTest(n=n, constant=constant):
                    self.compare(time, flux, np.full(n, .001), options, f'short:{n}:constant={constant}',
                                 expect_internal_roundoff_difference=(n == 101 and constant))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--backend', choices=('portable', 'native-accelerate'), default='portable')
    args, rest = parser.parse_known_args()
    BACKEND = args.backend
    started = datetime.now(timezone.utc).isoformat()
    if args.download:
        for product in PRODUCTS:
            acquire(CACHE, product, download=True)
    result = unittest.main(argv=[sys.argv[0]] + rest, exit=False).result
    if args.report and result.wasSuccessful():
        source = BENCHMARK_DIR / 'rust-provider/src/ops/flatten.rs'
        report = {'schemaVersion': 1, 'startedAt': started, 'completedAt': datetime.now(timezone.utc).isoformat(),
                  'scope': 'lightcurve.flatten; sorted finite distinct float64 times; finite/NaN flux; valid positive nonzero trend; default SciPy interp mode; no explicit mask; supported window/order/iteration/sigma/gap options',
                  'backend': BACKEND,
                  'nativeSavgolAbi': 'apple-accelerate-newlapack-lp64' if BACKEND == 'native-accelerate' else None,
                  'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                                  'lightkurve': lk.__version__, 'astropy': astropy.__version__, 'numpy': np.__version__,
                                  'scipy': scipy.__version__},
                  'sources': [{'id': p['id'], 'filename': p['filename'], 'url': p['url'],
                               'sha256': digest(acquire(CACHE, p, download=False)[0])} for p in PRODUCTS],
                  'selection': 'All finite TIME rows, stable ascending; no cadence subsampling or quality mask; full SAP_FLUX/PDCSAP_FLUX and errors promoted to float64',
                  'tolerances': {'strictRtol': RTOL, 'strictAtol': ATOL,
                                 'newDomainBudget': 'Strict budget plus L1 distance between native SG coefficients and 80-digit exact projection, times input max amplitude and interpolation weight amplification; propagated through division'},
                  'internalMembership': 'Exact per-iteration rows, segment cuts, and anchors; portable backend retains explicit zero-variance constant101 counterexample with strict public-output budget',
                  'excluded': ['singleton/one-anchor interpolation', 'zero or nonfinite trend', 'nonfinite times', 'infinite flux', 'explicit mask or alternate SciPy modes', 'host-float32 SciPy intermediates; exact float32 source values are promoted to float64'],
                  'seed': 20261202,
                  'testSourceSha256': digest(Path(__file__)), 'rustSourceSha256': digest(source),
                  'rustBinarySha256': digest(BINARY),
                  'nativeSavgolSourceSha256': digest(ROOT / 'crates/astro-numerics/src/native_savgol.rs'),
                  'traceBinarySha256': digest(TRACE_BINARY),
                  'traceSourceSha256': digest(Path(__file__).parent / 'trace-provider/src/main.rs'),
                  'traceCargoLockSha256': digest(Path(__file__).parent / 'trace-provider/Cargo.lock'),
                  'workspaceCargoLockSha256': digest(ROOT / 'Cargo.lock'),
                  'rustc': subprocess.run(['rustc', '--version'], text=True, capture_output=True, check=True).stdout.strip(),
                  'cases': EVIDENCE}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    sys.exit(0 if result.wasSuccessful() else 1)
