"""Same-value native small-DBDSDC U/VT alignment controls, no astronomy I/O."""
import ctypes
import ctypes.util
import hashlib
import json
import platform
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
independent_path=ROOT/'.cache/lightkurve-parity/bdsqr-independent-newlapack-native.json'
actual_path=ROOT/'.cache/lightkurve-parity/pca-general-svd/leaves.json'
destination=ROOT/'.cache/lightkurve-parity/pca-general-svd/bidiagonal-alignment-native.json'
metadata={'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'sourceHashes':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()for path in[independent_path,actual_path]},
    'nativeBinding':'Accelerate dbdsdc$NEWLAPACK; LDU=n/n+1 plus actual driver LDU; LDVT=n; separate owner buffers offset0/1 float64',
    'numpy':np.__version__,'platform':platform.platform()}
if destination.exists()and json.loads(destination.read_text())['metadata']==metadata:
    print('Reusing',destination);raise SystemExit
lib=ctypes.CDLL(ctypes.util.find_library('Accelerate'));routine=getattr(lib,'dbdsdc$NEWLAPACK')
I,D=ctypes.c_int,ctypes.c_double;PI,PD=ctypes.POINTER(I),ctypes.POINTER(D)
routine.argtypes=[ctypes.c_char_p,ctypes.c_char_p,PI,PD,PD,PD,PI,PD,PI,PD,PI,PD,PI,PI];routine.restype=None
def ptr(a):return a.ctypes.data_as(PD)
def solve(d,e,uplo,left_offset,right_offset,left_ld):
    d=np.array(d,dtype='d');n=len(d);e=np.array([*e,0.],dtype='d')
    uowner=np.zeros(left_ld*n+1);vowner=np.zeros(n*n+1)
    if uowner.ctypes.data%16 or vowner.ctypes.data%16:raise ValueError('Owner alignment changed')
    u=uowner[left_offset:left_offset+left_ld*n].reshape(left_ld,n,order='F')
    vt=vowner[right_offset:right_offset+n*n].reshape(n,n,order='F')
    q,iq=np.zeros(1),np.zeros(1,dtype=np.int32);work=np.zeros(3*n*n+4*n+64);iwork=np.zeros(8*n+64,dtype=np.int32)
    ni,ldu,info=I(n),I(left_ld),I(0)
    routine(uplo.encode(),b'I',ctypes.byref(ni),ptr(d),ptr(e),ptr(u),ctypes.byref(ldu),ptr(vt),ctypes.byref(ni),ptr(q),iq.ctypes.data_as(PI),ptr(work),iwork.ctypes.data_as(PI),ctypes.byref(info),I(1),I(1))
    return {'leftAlignment':int(u.ctypes.data%16),'rightAlignment':int(vt.ctypes.data%16),
        'leftLeadingDimension':left_ld,'diagonal':d.tolist(),'left':u[:n].tolist(),'rightTranspose':vt.tolist(),'info':info.value}
independent=json.loads(independent_path.read_text());actual=json.loads(actual_path.read_text());bases=[];results=[]
for row in independent['cases']:
    if row['expectedSmallDivideConquer']is None or int(row['id'].split('-')[-2])>=4:continue
    bases.append({'id':'independent:'+row['id'],'family':'independent','d':row['d'],'e':row['e'],'uplo':row['uplo'],
        'leftLeadingDimensions':[len(row['d']),len(row['d'])+1],'canonical':row['expectedSmallDivideConquer']})
for row in actual['cases']:
    bases.append({'id':'actual:'+row['id'],'family':'actual','d':row['diagonal'],'e':row['offdiagonal'],'uplo':row['uplo'],
        'leftLeadingDimensions':sorted(set([row['n'],row['actualDgesddLdu']])),
        'canonical':{'diagonal':row['expectedDiagonal'],'left':row['expectedU'],'rightTranspose':row['expectedVt']}})
rng=np.random.default_rng(0x4E45475A45)
for n in[1,2,3,4,5,6,18,25]:
    for uplo in['U','L']:
        for mode in['normal-offdiagonal','zero-offdiagonal']:
            d=np.full(n,-0.);e=rng.normal(size=n-1)if mode=='normal-offdiagonal'else np.full(n-1,-0.)
            bases.append({'id':f'independent:negative-zero-{n}-{uplo}-{mode}','family':'independent',
                'd':d.tolist(),'e':e.tolist(),'uplo':uplo,'leftLeadingDimensions':[n,n+1],
                'canonical':solve(d,e,uplo,0,0,n)})
for base in bases:
    for left_ld in base['leftLeadingDimensions']:
        for left_offset in[0,1]:
            for right_offset in[0,1]:
                expected=solve(base['d'],base['e'],base['uplo'],left_offset,right_offset,left_ld)
                if not left_offset and not right_offset and left_ld==len(base['d']):
                    for field in['diagonal','left','rightTranspose']:
                        if not np.array_equal(expected[field],base['canonical'][field]):raise ValueError(('Canonical reference changed',base['id'],field))
                results.append({'id':base['id'],**expected})
    del base['canonical']
destination.write_text(json.dumps({'metadata':metadata,'bases':bases,'results':results},separators=(',',':'))+'\n')
print('Captured',len(bases),'same-value pairs and',len(results),'native alignment decompositions')
