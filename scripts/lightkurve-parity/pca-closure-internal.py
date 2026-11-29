"""Capture reusable content-addressed native PCA internal operations offline.

Only cached astronomy inputs are read. Production and the reference oracle are
unchanged; wrapped functions return the original results and preserve storage.
"""
import argparse
import hashlib
import importlib.util
import json
import warnings
from pathlib import Path
import fbpca
import numpy as np
from reference import ROOT, write_json

spec = importlib.util.spec_from_file_location("pca_closure_native", Path(__file__).with_name("pca-closure-native.py"))
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append')
    args = parser.parse_args()
    directory=ROOT/'.cache/lightkurve-parity/pca-closure-internal'
    directory.mkdir(exist_ok=True)
    plan=json.loads((ROOT/'.cache/lightkurve-parity/workflows/plan.json').read_text())
    cases={c['id']:c for c in plan['cases']};sources={s['id']:s for s in plan['sources']}
    selected=args.case or ['kepler-tpf-pld-309eb08383bfdc0c','kepler-tpf-pld-81d83b61f16a498c','k2-tpf-pld-309eb08383bfdc0c']
    for case_id in selected:
        fixture=json.loads((ROOT/'.cache/lightkurve-parity/pld-prestage-audit'/f'{case_id}.json').read_text())
        matrices={}; stages=[]; current=None
        def remember(value):
            array=np.asarray(value)
            canonical=np.ascontiguousarray(array)
            digest=hashlib.sha256(str(array.shape).encode()+array.dtype.str.encode()+canonical.tobytes()).hexdigest()
            if digest not in matrices:
                matrices[digest]={'shape':array.shape,'dtype':array.dtype.str,'values':array}
            return {'sha256':digest,'strides':array.strides,'layout':'C'if array.flags.c_contiguous else'F'if array.flags.f_contiguous else'strided'}
        originals={name:getattr(fbpca,name) for name in ['pca','mult','lu','qr','svd']}
        original_uniform=np.random.uniform
        def trace_pca(A,k=6,*args,**kwargs):
            nonlocal current
            current={'name':fixture['stages'][len(stages)]['name'],'input':remember(A),'center':remember((A.sum(axis=0)/A.shape[0]).reshape(1,-1)),'k':k,'n_iter':kwargs.get('n_iter',2),'operations':[]}
            stages.append(current)
            result=originals['pca'](A,k,*args,**kwargs)
            current['result']=[remember(v) for v in result]
            current=None
            return result
        def mult(A,B):
            result=originals['mult'](A,B)
            if current is not None:current['operations'].append({'kind':'mult','left':remember(A),'right':remember(B),'result':remember(result)})
            return result
        def lu(A,*args,**kwargs):
            result=originals['lu'](A,*args,**kwargs)
            if current is not None:current['operations'].append({'kind':'lu','input':remember(A),'result':[remember(v)for v in result]})
            return result
        def qr(A,*args,**kwargs):
            result=originals['qr'](A,*args,**kwargs)
            if current is not None:current['operations'].append({'kind':'qr','input':remember(A),'result':[remember(v)for v in result]})
            return result
        def svd(A,*args,**kwargs):
            result=originals['svd'](A,*args,**kwargs)
            if current is not None:current['operations'].append({'kind':'svd','input':remember(A),'result':[remember(v)for v in result]})
            return result
        def uniform(*args,**kwargs):
            result=original_uniform(*args,**kwargs)
            if current is not None:current['operations'].append({'kind':'uniform','result':remember(result)})
            return result
        fbpca.pca=trace_pca;fbpca.mult=mult;fbpca.lu=lu;fbpca.qr=qr;fbpca.svd=svd;np.random.uniform=uniform
        try:
            source=sources[cases[case_id]['dataset']]
            result=native.run_native(source,fixture['config'],fixture['stages'])
        finally:
            for name,function in originals.items():setattr(fbpca,name,function)
            np.random.uniform=original_uniform
        output=directory/f'{case_id}.json'
        write_json(output,{'metadata':{'case':case_id,'sourceSha256':source['sha256'],'rawInputSha256':native.file_hash(source['path']),'generatorSha256':native.file_hash(__file__),'fbpcaSha256':native.file_hash(fbpca.__file__),'matrixSha256':plan['matrixSha256']},'stages':stages,'matrices':matrices})
        print(f'Captured {case_id}: {len(stages)} PCAstages/{len(matrices)} matrices ->{output}',flush=True)

if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        main()
