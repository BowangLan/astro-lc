"""Synthetic CBV Gaussian-prior oracle; no astronomical inputs or downloads.

Regenerate with the installed Lightkurve 2.6.0 environment:
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    python apps/web/tests/fixtures/generate-cbv-gaussian-reference.py

Upstream regression implementation (MIT; license in the CBV library directory):
https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/regressioncorrector.py
"""
import json
from pathlib import Path

import astropy
import astropy.units as u
from astropy.table import Table
import lightkurve as lk
from lightkurve.correctors.cbvcorrector import KeplerCotrendingBasisVectors
import numpy as np
import scipy


def inputs(rows, vectors, seed, clip):
    state = seed

    def next_value():
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state / 2**32 - 0.5

    # Deliberately non-unit, non-centered columns: CBV must not standardize them.
    columns = [[next_value() + (col + 1) / 10 for _ in range(rows)] for col in range(vectors)]
    errors = [1.3 + next_value() for _ in range(rows)]
    flux = []
    for row in range(rows):
        value = 50000 + next_value()
        for col in range(vectors):
            value += columns[col][row] * (col + 1) * 3.7
        if clip and row == 23:
            value += 1000
        flux.append(value)
    return np.array(columns).T, np.array(flux), np.array(errors), np.arange(rows) % 11 != 0


cases = []
for rows, vectors, seed, alpha, clip in [(73, 8, 42, 0, False), (137, 8, 91, 0.0001, True), (257, 8, 123, 0.7, False)]:
    X, flux, errors, mask = inputs(rows, vectors, seed, clip)
    time = np.arange(rows, dtype=float) + 1
    cadence = np.arange(rows)
    lc = lk.LightCurve(time=time, flux=flux * u.electron / u.second,
                      flux_err=errors * u.electron / u.second, cadenceno=cadence,
                      meta={"MISSION": "Kepler"})
    table = Table({**{f"VECTOR_{col+1}": X[:, col] for col in range(vectors)}, "CADENCENO": cadence},
                  meta={"CBV_TYPE": "SingleScale", "MISSION": "Kepler"})
    corrector = lk.correctors.CBVCorrector(lc, do_not_load_cbvs=True)
    corrector.cbvs = [KeplerCotrendingBasisVectors(data=table, time=lc.time)]
    result = corrector.correct_gaussian_prior(cbv_indices=[np.arange(1, vectors + 1)], alpha=alpha,
                                            cadence_mask=mask, niters=5)
    cases.append(dict(rows=rows, vectors=vectors, seed=seed, alpha=alpha, clip=clip,
                      expected=dict(coefficients=corrector.coefficients.tolist(), model=corrector.model_lc.flux.value.tolist(),
                                    flux=result.flux.value.tolist(), fluxError=result.flux_err.value.tolist(),
                                    fitMask=(mask & ~corrector.outlier_mask).tolist())))

output = dict(versions=dict(lightkurve=lk.__version__, numpy=np.__version__, scipy=scipy.__version__, astropy=astropy.__version__),
              numpyGit=np.version.git_revision, blas=np.__config__.CONFIG["Build Dependencies"]["blas"], cases=cases)
Path(__file__).with_name("cbv-gaussian-reference.json").write_text(json.dumps(output, indent=2) + "\n")
