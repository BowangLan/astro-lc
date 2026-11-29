"""Challenge each native regression solve through distinct native LAPACK entry points.

C/F source layouts are tested explicitly. This is a control on the requested
vendor kernel, not a tolerance-based comparison or a production backend switch.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import lapack
from reference import ROOT,write_json


def compare(a,b):
    a=np.asarray(a).ravel();b=np.asarray(b).ravel();same=(a==b)|(np.isnan(a)&np.isnan(b))
    finite=np.isfinite(a)&np.isfinite(b)
    return {'exact':bool(same.all()),'mismatches':int((~same).sum()),
            'maxAbsoluteError':float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=ROOT/'.cache/lightkurve-parity')
    p.add_argument('--output',type=Path,default=ROOT/'.cache/lightkurve-parity/regression-closure-native-kernels.json')
    a=p.parse_args();results=[]
    for path in sorted((a.cache/'regression-closure-native').glob('*.json.gz')):
        with gzip.open(path,'rt')as f:x=json.load(f)
        normal=np.asarray(x['normal']);target=np.asarray(x['target']);expected=np.asarray(x['coefficients'])
        controls={}
        for order in ['C','F']:
            matrix=np.array(normal,order=order);right=target.copy()
            lu,piv,result,info=lapack.dgesv(matrix,right)
            factor,piv2,info2=lapack.dgetrf(matrix)
            decomposed,info3=lapack.dgetrs(factor,piv2,right)
            supplied_lu,info4=lapack.dgetrs(lu,piv,right)
            controls[order]={'sourceFlags':{'c':bool(matrix.flags.c_contiguous),'f':bool(matrix.flags.f_contiguous)},
                'sourceStrides':list(matrix.strides),'dgesvInfo':info,'dgetrfInfo':info2,'dgetrsInfo':info3,
                'dgesv':compare(result,expected),'dgetrfThenDgetrs':compare(decomposed,expected),
                'dgetrsWithDgesvFactors':compare(supplied_lu,expected),
                'factorization':compare(factor,lu),'pivotsExact':bool(np.array_equal(piv,piv2))}
        first=x['firstFit'];first_normal=np.asarray(first['normal']);first_target=np.asarray(first['target']);first_expected=np.asarray(first['coefficients'])
        first_lu,first_piv,first_result,first_info=lapack.dgesv(first_normal,first_target)
        first_factor,first_piv2,first_info2=lapack.dgetrf(first_normal)
        first_decomposed,first_info3=lapack.dgetrs(first_factor,first_piv2,first_target)
        first_supplied,first_info4=lapack.dgetrs(first_lu,first_piv,first_target)
        results.append({'id':x['id'],'sparse':x['config']['sparse'],'coefficientCount':len(target),
            'nativeTraceSha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'matrixSha256':x['matrixSha256'],'traceSchemaVersion':x['schemaVersion'],
            'nativeArrayOracleExact':x['nativeArrayOracleExact'],'controls':controls,
            'firstFitControls':{'dgesv':compare(first_result,first_expected),'dgetrfThenDgetrs':compare(first_decomposed,first_expected),
                'dgetrsWithDgesvFactors':compare(first_supplied,first_expected),'info':[first_info,first_info2,first_info3,first_info4]}})
        if len(results)%50==0:print('Native kernel controls',len(results),flush=True)
    out={'schemaVersion':2,'traceSchemaVersion':3,'matrixSha256':results[0]['matrixSha256'],
        'validatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'comparison':'Exact numeric array equality; signed zeros equal; no tolerance.',
        'cases':len(results),'results':results}
    write_json(a.output,out)
    print(a.output)

if __name__=='__main__':main()
