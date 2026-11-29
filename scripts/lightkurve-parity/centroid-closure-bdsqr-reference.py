"""Independent native bidiagonal-SVD and scalar-rotation controls, no FITS I/O."""
import ctypes
import ctypes.util
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / '.cache/lightkurve-parity/bdsqr-independent-newlapack-native.json'
library = ctypes.util.find_library('Accelerate')
native = ctypes.CDLL(library)
I, D = ctypes.c_int, ctypes.c_double
P = ctypes.POINTER(D)
metadata = {'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'numpy': np.__version__, 'nativeLibrary': library, 'platform': platform.platform(),
            'seed': 0x4244535152, 'nativeBinding': '$NEWLAPACK (same as SciPy reference)'}
if path.exists() and json.loads(path.read_text())['metadata'] == metadata:
    print('Reusing', path)
    raise SystemExit

def ptr(a):
    return a.ctypes.data_as(P)

def bidiagonal(d, e, uplo='U'):
    d = np.array(d, dtype='d'); n = len(d)
    e = np.array([*e, 0.], dtype='d')
    u = np.eye(n, order='F'); vt = np.eye(n, order='F'); c = np.zeros((n, 1), order='F')
    work = np.zeros(4*n); ni, zero, one, info = I(n), I(0), I(1), I(0)
    getattr(native,'dbdsqr$NEWLAPACK')(ctypes.c_char_p(uplo.encode()), ctypes.byref(ni), ctypes.byref(ni), ctypes.byref(ni),
                   ctypes.byref(zero), ptr(d), ptr(e), ptr(vt), ctypes.byref(ni), ptr(u),
                   ctypes.byref(ni), ptr(c), ctypes.byref(ni), ptr(work), ctypes.byref(info), I(1))
    return {'diagonal': d.tolist(), 'left': u.tolist(), 'rightTranspose': vt.tolist(), 'info': info.value}

def divide_conquer(d, e, uplo='U'):
    d = np.array(d, dtype='d'); n = len(d)
    e = np.array([*e, 0.], dtype='d'); u = np.zeros((n,n), order='F'); vt = np.zeros((n,n), order='F')
    q = np.zeros(1); iq = np.zeros(1, dtype=np.int32)
    work = np.zeros(3*n*n+4*n); iwork = np.zeros(8*n, dtype=np.int32)
    ni, info = I(n), I(0)
    getattr(native,'dbdsdc$NEWLAPACK')(ctypes.c_char_p(uplo.encode()), ctypes.c_char_p(b'I'), ctypes.byref(ni), ptr(d),
                   ptr(e), ptr(u), ctypes.byref(ni), ptr(vt), ctypes.byref(ni), ptr(q),
                   iq.ctypes.data_as(ctypes.POINTER(I)), ptr(work),
                   iwork.ctypes.data_as(ctypes.POINTER(I)), ctypes.byref(info), I(1), I(1))
    return {'diagonal': d.tolist(), 'left': u.tolist(), 'rightTranspose': vt.tolist(), 'info': info.value}

rng = np.random.default_rng(metadata['seed'])
cases = []
for n in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 17, 18, 19, 24, 25, 31, 32]:
    for group in ['normal', 'positive', 'graded', 'split', 'repeated', 'zero', 'rank-deficient', 'binary-scaled', 'mixed-scale']:
        for trial in range(16):
            d, e = rng.normal(size=n), rng.normal(size=n-1)
            if group == 'positive': d, e = abs(d), abs(e)
            if group == 'graded':
                scale = np.exp2(np.linspace(-15, 15, n)); d *= scale; e *= scale[:-1]
            if group == 'split' and n > 1: e[trial % (n-1)] = 0.
            if group == 'repeated': d = np.ones(n); e *= 1e-16
            if group == 'zero': d, e = np.zeros(n), np.zeros(n-1)
            if group == 'rank-deficient': d[trial % n] = 0.
            if group == 'binary-scaled':
                scale = 2.**(350 if trial % 2 else -350); d *= scale; e *= scale
            if group == 'mixed-scale':
                d *= np.exp2(rng.integers(-300,300,size=n)); e *= np.exp2(rng.integers(-300,300,size=n-1))
            for uplo in ['U', 'L']:
                cases.append({'id': f'{group}-{n}-{trial}-{uplo}', 'uplo': uplo,
                              'd': d.tolist(), 'e': e.tolist(), 'expected': bidiagonal(d,e,uplo),
                              'expectedSmallDivideConquer': divide_conquer(d,e,uplo) if n <= 25 else None})
helpers = []
for trial in range(4096):
    f, g, h = rng.normal(size=3) * np.exp2(rng.integers(-600, 600, size=3))
    if trial < 4: f, g = [(0.,-2.),(-2.,0.),(0.,0.),(-2.,3.)][trial]
    fd, gd, hd, c, s, r, minimum, maximum = map(D, [f,g,h,0,0,0,0,0])
    getattr(native,'dlartg$NEWLAPACK')(*map(ctypes.byref, [fd,gd,c,s,r]))
    getattr(native,'dlas2$NEWLAPACK')(*map(ctypes.byref, [fd,gd,hd,minimum,maximum]))
    helpers.append({'f': f, 'g': g, 'h': h, 'rotation': [c.value,s.value,r.value],
                    'singular': [minimum.value, maximum.value]})
path.write_text(json.dumps({'metadata':metadata,'cases':cases,'helpers':helpers}, separators=(',',':'))+'\n')
print('Captured',len(cases),'BDSQR arrays and',len(helpers),'scalar controls')
