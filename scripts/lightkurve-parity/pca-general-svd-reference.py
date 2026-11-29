"""Native general-SVD reduction and bidiagonal leaf targets from cached traces.

Read-only diagnostics: every original SVD input/output is replayed unchanged.
The reduction uses the pinned DGESDD fast QR/LQ or direct-bidiagonal branches.
"""
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lapack, svd

from reference import ROOT, environment, write_json

I = ctypes.c_int
D = ctypes.c_double
PI, PD = ctypes.POINTER(I), ctypes.POINTER(D)
lib = ctypes.CDLL('/System/Library/Frameworks/Accelerate.framework/Accelerate')

def routine(name, arguments):
    function = getattr(lib, name + '$NEWLAPACK')
    function.argtypes = arguments
    function.restype = None
    return function

gelqf = routine('dgelqf', [PI, PI, PD, PI, PD, PD, PI, PI])
orglq = routine('dorglq', [PI, PI, PI, PD, PI, PD, PD, PI, PI])
gebrd = routine('dgebrd', [PI, PI, PD, PI, PD, PD, PD, PD, PD, PI, PI])
bdsdc = routine('dbdsdc', [ctypes.c_char_p, ctypes.c_char_p, PI, PD, PD, PD, PI, PD, PI, PD, PI, PD, PI, PI])

def ptr(array):
    return array.ctypes.data_as(PD)

def workspace_call(function, prefix):
    work, length, info = np.zeros(1), I(-1), I(0)
    function(*prefix, ptr(work), ctypes.byref(length), ctypes.byref(info))
    if info.value:
        raise ValueError(f'Workspace query failed: {info.value}')
    length = I(max(1, int(work[0])))
    work = np.zeros(length.value)
    function(*prefix, ptr(work), ctypes.byref(length), ctypes.byref(info))
    if info.value:
        raise ValueError(f'Native reduction failed: {info.value}')

def lq_factor(matrix):
    a = np.array(matrix, dtype='d', order='F')
    m, n, lda = I(a.shape[0]), I(a.shape[1]), I(a.shape[0])
    tau = np.zeros(min(a.shape))
    prefix = [ctypes.byref(m), ctypes.byref(n), ptr(a), ctypes.byref(lda), ptr(tau)]
    workspace_call(gelqf, prefix)
    packed = a.copy()
    k = I(min(a.shape))
    workspace_call(orglq, [ctypes.byref(m), ctypes.byref(n), ctypes.byref(k), ptr(a), ctypes.byref(lda), ptr(tau)])
    return packed, tau, a

def bidiagonal_factor(matrix):
    a = np.array(matrix, dtype='d', order='F')
    m, n, lda = I(a.shape[0]), I(a.shape[1]), I(a.shape[0])
    size = min(a.shape)
    diagonal, offdiagonal = np.zeros(size), np.zeros(size)
    tauq, taup = np.zeros(size), np.zeros(size)
    workspace_call(gebrd, [ctypes.byref(m), ctypes.byref(n), ptr(a), ctypes.byref(lda), ptr(diagonal), ptr(offdiagonal), ptr(tauq), ptr(taup)])
    return a, diagonal, offdiagonal[:size - 1], tauq, taup

def bidiagonal_svd(diagonal, offdiagonal, uplo, ldu=None):
    size = len(diagonal)
    n, ld_u, ld_v = I(size), I(ldu or size), I(size)
    d = np.array(diagonal, dtype='d')
    e = np.zeros(size)
    e[:len(offdiagonal)] = offdiagonal
    u, vt = np.zeros((ld_u.value, size), order='F'), np.zeros((size, size), order='F')
    q, iq = np.zeros(1), np.zeros(1, dtype=np.int32)
    work, iwork, info = np.zeros(3 * size * size + 4 * size + 64), np.zeros(8 * size + 64, dtype=np.int32), I(0)
    bdsdc(uplo.encode(), b'I', ctypes.byref(n), ptr(d), ptr(e), ptr(u), ctypes.byref(ld_u), ptr(vt), ctypes.byref(ld_v),
          ptr(q), iq.ctypes.data_as(PI), ptr(work), iwork.ctypes.data_as(PI), ctypes.byref(info), I(1), I(1))
    if info.value:
        raise ValueError(f'Native DBDSDC failed: {info.value}')
    return d, u[:size].copy(), vt


def main():
    cache = ROOT / '.cache/lightkurve-parity'
    output = cache / 'pca-general-svd'
    output.mkdir(exist_ok=True)
    native_environment = environment()
    reference_index = json.loads((cache / 'workflows/reference-index.json').read_text())
    if native_environment != reference_index['environment']:
        raise ValueError('Native runtime differs from the unchanged oracle')
    inputs = {}
    for path in sorted((cache / 'pca-closure-internal').glob('*.json')):
        archive = json.loads(path.read_text())
        if not isinstance(archive, dict) or 'stages' not in archive:
            continue
        for stage_index, stage in enumerate(archive['stages']):
            for operation in stage['operations']:
                if operation['kind'] != 'svd':
                    continue
                meta = archive['matrices'][operation['input']['sha256']]
                matrix = np.asarray(meta['values'], dtype='d')
                if min(matrix.shape) <= 2:
                    continue
                key = hashlib.sha256(str(matrix.shape).encode() + matrix.tobytes()).hexdigest()
                def values(ref):
                    return np.asarray(archive['matrices'][ref['sha256']]['values'])
                owner = {'id': archive['metadata']['case'], 'stageIndex': stage_index,
                         'stageName': stage['name'], 'archivePath': str(path.relative_to(ROOT)),
                         'archiveSha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                if key not in inputs:
                    inputs[key] = {'input': matrix, 'expected': [values(ref) for ref in operation['result']], 'owners': []}
                inputs[key]['owners'].append(owner)
    leaves, reductions = [], []
    for key, case in inputs.items():
        matrix = case['input']
        native_u, native_s, native_vt = svd(matrix, full_matrices=False, lapack_driver='gesdd')
        if not all(np.array_equal(a, b) for a, b in zip([native_u, native_s, native_vt], case['expected'])):
            raise ValueError(f'Original native SVD replay failed: {case["owners"]}')
        rows, columns = matrix.shape
        size = min(matrix.shape)
        threshold = int(size * 11 / 6)
        reduction = None
        if rows >= columns and rows >= threshold:
            packed, tau, _, info = lapack.dgeqrf(np.array(matrix, order='F'))
            q, _ = lapack.dorgqr(packed.copy(), tau)[:2]
            triangular = np.triu(packed[:size, :size])
            route = 'qr'
            reduction = {'packed': packed, 'tau': tau, 'orthogonal': q}
        elif columns > rows and columns >= threshold:
            packed, tau, q = lq_factor(matrix)
            triangular = np.tril(packed[:size, :size])
            route = 'lq'
            reduction = {'packed': packed, 'tau': tau, 'orthogonal': q}
        else:
            triangular = matrix
            route = 'direct'
        bidiagonal, d, e, tauq, taup = bidiagonal_factor(triangular)
        uplo = 'U' if triangular.shape[0] >= triangular.shape[1] else 'L'
        singular, leaf_u, leaf_vt = bidiagonal_svd(d, e, uplo)
        actual_ldu = rows if route == 'qr' else size
        _, padded_u, padded_vt = bidiagonal_svd(d, e, uplo, actual_ldu)
        leaf = {'id': key, 'owners': case['owners'], 'n': size, 'uplo': uplo,
                'driver': 'DBDSDC(COMPQ=I), small leaf DLASDQ/DBDSQR',
                'ncvt': size, 'nru': size, 'ncc': 0, 'ldu': size, 'ldvt': size,
                'actualDgesddLdu': actual_ldu, 'diagonal': d, 'offdiagonal': e,
                'initialU': np.eye(size), 'initialVt': np.eye(size),
                'expectedDiagonal': singular, 'expectedU': leaf_u, 'expectedVt': leaf_vt,
                'paddedAccumulatorUExact': bool(np.array_equal(leaf_u, padded_u)),
                'paddedAccumulatorVtExact': bool(np.array_equal(leaf_vt, padded_vt)),
                'wholeDgesddSingularValuesExact': bool(np.array_equal(singular, native_s))}
        leaves.append(leaf)
        payload = {'metadata': {'inputSha256': key, 'nativeEnvironment': native_environment},
                   'owners': case['owners'], 'input': matrix, 'expectedU': native_u,
                   'expectedS': native_s, 'expectedVt': native_vt, 'route': route,
                   'reduction': reduction, 'triangular': triangular,
                   'bidiagonalPacked': bidiagonal, 'diagonal': d, 'offdiagonal': e,
                   'tauq': tauq, 'taup': taup, 'leaf': leaf}
        write_json(output / (key + '.json'), payload)
        reductions.append({'id': key, 'route': route, 'shape': list(matrix.shape),
                           'path': str((output / (key + '.json')).relative_to(ROOT)),
                           'singularValuesExact': leaf['wholeDgesddSingularValuesExact']})
    write_json(output / 'leaves.json', {'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                      'nativeEnvironment': native_environment, 'cases': leaves})
    write_json(output / 'manifest.json', reductions)
    print(f'Captured {len(leaves)} actual leaves; whole-driver singular values exact {sum(x["singularValuesExact"] for x in reductions)}/{len(reductions)}')
    print([(x['shape'], x['route'], x['singularValuesExact']) for x in reductions])


if __name__ == '__main__':
    main()
