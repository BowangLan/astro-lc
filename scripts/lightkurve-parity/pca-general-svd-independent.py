"""Independent native DGESDD and fast-LQ controls; no astronomy data access."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from scipy.linalg import lapack, svd

from reference import ROOT, environment, write_json

spec = importlib.util.spec_from_file_location('general_svd_native', Path(__file__).with_name('pca-general-svd-reference.py'))
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
rng = np.random.default_rng(0x4c51535644)
cases = []
shapes = [(3, 6), (3, 7), (4, 8), (5, 8), (5, 9), (5, 12), (5, 29), (5, 60),
          (6, 12), (7, 13), (8, 16), (12, 24), (16, 32), (18, 37), (18, 60), (18, 136),
          (24, 48), (25, 50), (3, 3), (5, 5), (5, 7), (7, 5), (18, 18), (18, 30),
          (473, 3), (512, 3), (512, 4), (473, 6), (512, 16), (512, 18), (512, 25)]
for shape in shapes:
    for group in ['normal', 'positive', 'cancellation', 'binary-scaled']:
        for trial in range(2):
            a = rng.normal(size=shape)
            if group == 'positive':
                a = np.abs(a) * 1e5
            elif group == 'cancellation':
                a[:, -1] = a[:, 0] + a[:, -1] * 1e-8
            elif group == 'binary-scaled':
                a = np.ldexp(a, rng.integers(-100, 101, size=shape[1]))
            u, s, vt = svd(a, full_matrices=False, lapack_driver='gesdd')
            native_workspace = int(lapack.dgesdd_lwork(*shape, compute_uv=1, full_matrices=0)[0])
            m, n = shape
            size = min(shape)
            threshold = int(size * 11 / 6)
            route = 'qr' if m >= n and m >= threshold else 'lq' if n > m and n >= threshold else 'direct'
            derived_workspace = (size * size + max(67 * size, 3 * size * size + 7 * size) if route != 'direct'
                                 else max(3 * size + 32 * (m + n), 3 * size * size + 7 * size))
            if native_workspace != derived_workspace:
                raise ValueError(f'Workspace derivation differs for {shape}: {native_workspace} != {derived_workspace}')
            reduction = None
            if route == 'lq':
                packed, tau, orthogonal = native.lq_factor(a)
                reduction = {'packed': packed, 'tau': tau, 'orthogonal': orthogonal}
            cases.append({'id': f'{m}-{n}-{group}-{trial}', 'route': route, 'input': a,
                          'expectedU': u, 'expectedS': s, 'expectedVt': vt, 'reduction': reduction,
                          'nativeWorkspace': native_workspace, 'leftAlignment': 8 * ((native_workspace + m * n) % 2),
                          'rightAlignment': 8 * ((native_workspace + m * n + m * size) % 2)})
for shape in [(3, 7), (5, 8), (18, 37), (473, 3), (512, 18), (25, 50)]:
    for group in ['zero', 'rank-one', 'repeated', 'global-small', 'global-large']:
        a = rng.normal(size=shape)
        if group == 'zero':
            a[:] = 0
        elif group == 'rank-one':
            a = np.arange(shape[0], dtype='d')[:, None] * np.ldexp(np.ones(shape[1]), np.arange(shape[1]) % 20)
        elif group == 'repeated':
            a[:] = 0
            np.fill_diagonal(a, 1)
        else:
            a = np.ldexp(a, -350 if group == 'global-small' else 350)
        u, s, vt = svd(a, full_matrices=False, lapack_driver='gesdd')
        m, n = shape
        size = min(shape)
        route = 'qr' if m >= n and m >= int(size * 11 / 6) else 'lq' if n > m and n >= int(size * 11 / 6) else 'direct'
        reduction = None
        if route == 'lq':
            packed, tau, orthogonal = native.lq_factor(a)
            reduction = {'packed': packed, 'tau': tau, 'orthogonal': orthogonal}
        workspace = int(lapack.dgesdd_lwork(*shape, compute_uv=1, full_matrices=0)[0])
        cases.append({'id': f'{m}-{n}-{group}', 'route': route, 'input': a, 'expectedU': u, 'expectedS': s,
                      'expectedVt': vt, 'reduction': reduction, 'nativeWorkspace': workspace,
                      'leftAlignment': 8 * ((workspace + m * n) % 2), 'rightAlignment': 8 * ((workspace + m * n + m * size) % 2)})
for c in cases:
    a = np.asarray(c['input'])
    size = min(a.shape)
    triangular = a
    if c['route'] == 'lq':
        triangular = np.tril(np.asarray(c['reduction']['packed'])[:, :size])
    elif c['route'] == 'qr':
        triangular = np.triu(lapack.dgeqrf(np.array(a, order='F'))[0][:size, :size])
    nonzero = np.abs(triangular[triangular != 0])
    c['nativeTriangularMinimumMagnitude'] = float(nonzero.min()) if nonzero.size else 0.0
    c['expectedPortable'] = bool(not np.any((nonzero < 2.0**-400) | (nonzero > 2.0**400)))
write_json(ROOT / '.cache/lightkurve-parity/pca-general-svd/independent.json', {
    'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'nativeEnvironment': environment(), 'cases': cases})
print(f'Captured {len(cases)} independent complete DGESDD controls')

# Keep portable whole-driver regressions for all captured branches and the
# independently discovered U-alignment witnesses. These are test inputs/targets,
# never application data or algorithm dispatch keys.
actual_manifest = __import__('json').loads((ROOT / '.cache/lightkurve-parity/pca-general-svd/manifest.json').read_text())
durable = []
for row in actual_manifest:
    c = __import__('json').loads((ROOT / row['path']).read_text())
    durable.append({'id': row['id'], 'expectedPortable': True, **{key: c[key] for key in ['input', 'expectedU', 'expectedS', 'expectedVt']}})
witnesses = ['3-7-positive-0', '3-7-cancellation-0', '3-7-cancellation-1', '5-8-binary-scaled-0',
             '5-29-normal-0', '5-29-cancellation-1', '7-13-binary-scaled-1', '473-3-normal-0',
             '473-3-positive-0', '473-3-positive-1', '512-3-normal-1', '25-50-normal-0', '512-25-binary-scaled-0', '5-8-zero', '3-7-repeated', '18-37-rank-one', '473-3-global-small', '512-18-global-large']
durable.extend({key: c[key] for key in ['id', 'input', 'expectedU', 'expectedS', 'expectedVt', 'expectedPortable']}
               for c in cases if c['id'] in witnesses)
write_json(ROOT / 'apps/web/tests/fixtures/pca-general-svd-reference.json', {
    'meaning': 'Native economic DGESDD arrays: all17actual inputs plus independent layout/alignment counterexamples and dimension25 controls.',
    'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'cases': durable})
print(f'Wrote {len(durable)} durable complete-SVD regression fixtures')
