"""Native two-column DGESDD decomposition controls, using cached inputs only."""
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import blas, qr, svd
from reference import ROOT, write_json

library = ctypes.CDLL('/System/Library/Frameworks/Accelerate.framework/Accelerate')
lasv2 = getattr(library, 'dlasv2$NEWLAPACK')
lasv2.argtypes = [ctypes.POINTER(ctypes.c_double)] * 9

def leaf(f, g, h):
    values = [ctypes.c_double(v) for v in [f, g, h, 0, 0, 0, 0, 0, 0]]
    lasv2(*[ctypes.byref(value) for value in values])
    return [value.value for value in values[3:]]

cases = []
ids = json.loads((ROOT / '.cache/lightkurve-parity/pca-closure-internal/full-svd-case-ids.json').read_text())
inputs = []
input_hashes = set()
for case_id in ids:
    fixture = json.loads((ROOT / '.cache/lightkurve-parity/pca-first-stage' / f'{case_id}.json').read_text())
    stage = fixture['stage']
    if len(stage['input'][0]) != 2:
        continue
    array = np.asarray(stage['input']) - np.ones((len(stage['input']), 1)).dot(np.asarray(stage['center']))
    inputs.append((case_id, array))
    input_hashes.add(hashlib.sha256(array.tobytes()).hexdigest())
for path in (ROOT / '.cache/lightkurve-parity/pca-closure-internal').glob('*.json'):
    archive = json.loads(path.read_text())
    if not isinstance(archive, dict) or 'stages' not in archive:
        continue
    for stage_index, stage in enumerate(archive['stages']):
        matrix = archive['matrices'][stage['input']['sha256']]
        if len(matrix['shape']) != 2 or matrix['shape'][1] != 2:
            continue
        operation = next(op for op in stage['operations'] if op['kind'] == 'svd')
        array = np.asarray(archive['matrices'][operation['input']['sha256']]['values'])
        key = hashlib.sha256(array.tobytes()).hexdigest()
        if key not in input_hashes:
            input_hashes.add(key)
            inputs.append((f"{archive['metadata']['case']}:stage-{stage_index}", array))
rng = np.random.default_rng(0x32535644)
for rows in [66, 67, 68, 69, 127, 128, 129, 256, 257, 472, 473, 474, 511, 512, 513]:
    for group in ['normal', 'positive', 'cancellation', 'binary-scaled', 'orthonormal', 'orthonormal-centered']:
        for seed_index in range(3):
            array = rng.normal(size=(rows, 2))
            if group == 'positive':
                array = np.abs(array) * 1e5
            elif group == 'cancellation':
                array[:, 1] = array[:, 0] + array[:, 1] * 1e-8
            elif group == 'binary-scaled':
                array = np.ldexp(array, rng.integers(-100, 101, size=2))
            elif group in ['orthonormal', 'orthonormal-centered']:
                array = qr(array, mode='economic')[0]
                if group == 'orthonormal-centered':
                    array -= array.mean(axis=0)
            inputs.append((f'{group}-{rows}-{seed_index}', array))
for case_id, array in inputs:
    q, r = qr(array, mode='economic')
    u, s, vt = svd(array, full_matrices=False)
    leaf_u, leaf_s, leaf_vt = svd(r, full_matrices=False)
    cases.append({'id': case_id, 'a': array, 'q': q, 'r': r, 'u': u, 's': s, 'vt': vt,
                  'leafU': leaf_u, 'leafS': leaf_s, 'leafVt': leaf_vt,
                  'firstReflectorNorm': blas.dnrm2(array[1:, 0]),
                  'lasv2': leaf(r[0, 0], r[0, 1], r[1, 1])})
triangles = []
for index in range(256):
    f, g, h = np.ldexp(rng.normal(size=3), rng.integers(-100, 101, size=3))
    triangles.append({'f': f, 'g': g, 'h': h, 'expected': leaf(f, g, h)})
for index in range(768):
    f, g, h = rng.normal(size=3)
    if index % 3 == 0:
        h = f * (1 + rng.normal() * 1e-10)
    if index % 7 == 0:
        g *= 1e-10
    triangles.append({'f': f, 'g': g, 'h': h, 'expected': leaf(f, g, h)})
directory = ROOT / '.cache/lightkurve-parity/pld-two-column-svd'
directory.mkdir(exist_ok=True)
write_json(directory / 'native.json', {'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                      'cases': cases, 'triangles': triangles})
selected = [case for case in cases if '-pld-' in case['id'] or
            case['id'] in ['normal-67-2', 'positive-67-2', 'normal-127-2'] or
            any(case['id'] == f'{group}-{rows}-0' for group in ['normal', 'positive', 'cancellation', 'binary-scaled', 'orthonormal', 'orthonormal-centered'] for rows in [66, 67, 68, 69])]
write_json(ROOT / 'apps/web/tests/fixtures/pca-two-column-svd-reference.json', {
    'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'meaning': 'Independent native DGESDD results; includes all 12 actual two-column PCA inputs, all four row-tail sizes, tiny-norm counterexamples, and tied spectra.',
    'cases': [{key: case[key] for key in ['id', 'a', 'u', 's', 'vt']} for case in selected],
})
norm_corpus = json.loads((ROOT / '.cache/lightkurve-parity/pca-norm-native-independent.json').read_text())
norm_cases = [case for case in norm_corpus if case['id'] in ['7-0', '11-2', '63-0', '65-0', '474-0', '798-0', '818-0']]
norm_cases.extend({'id': case['id'], 'values': np.asarray(case['a'])[1:, 0],
                   'expected': case['firstReflectorNorm']} for case in cases
                  if case['id'] in ['normal-67-2', 'positive-67-2', 'normal-127-2'])
norm_tail_counterexample = [1.3844209256449596, -1.2348934493686399, 0.04403901395919954, 1.9913645167563196, -1.8719573899812134, -0.32943405536195597, 0.6432441878379582, -0.18050397700961693, 0.013687438741451988, 0.017079987260803054, 1.1228854541548836, -0.043544767348704216, 0.20198318608718047, 0.6432922512065209, 2.2039911680204147, 1.2415465021090022, -0.4430238066454986, 0.7884712034299034, -1.2245368219803259, 0.6943863410537248, 0.2755228881208571, 1.1834757616477682, 0.23231921898417923, -1.3548960851961758, -0.21221978192336688]
norm_cases.append({'id': 'contiguous-tail-one-25', 'values': norm_tail_counterexample,
                   'expected': blas.dnrm2(np.asarray(norm_tail_counterexample))})
write_json(ROOT / 'apps/web/tests/fixtures/pca-reflector-norm-reference.json', {
    'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'meaning': 'Independent native DNRM2 counterexamples distinguish contracted tail updates.',
    'cases': norm_cases,
})
print(f'Captured {len(cases)} two-column decompositions and {len(triangles)} native DLASV2 controls')
