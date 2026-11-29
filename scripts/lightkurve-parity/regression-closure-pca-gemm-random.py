"""Independent native DGEMM fixtures at PCA-relevant dimensions and boundaries."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from reference import ROOT, write_json

directory=ROOT/'.cache/lightkurve-parity/regression-closure-pca-gemm-random'
directory.mkdir(exist_ok=True)
rng=np.random.default_rng(0x50434147454d4d)
shapes=[(2,2),(3,3),(4,4),(8,8),(16,16),(31,17),(32,33),(64,18),(128,18),
        (473,5),(512,18),(18,60),(18,816),(816,18),(18,512)]
manifest=[]
for rows,width in shapes:
    for inner in [1,2,3,4,7,8,15,16,31,32,63,64,127,128,255,256,257,511,512,513,816]:
        # Different scales create nontrivial product rounding/cancellation.
        left=rng.normal(size=(rows,inner))*np.exp2(rng.integers(-12,13,size=(rows,inner)))
        right=rng.normal(size=(inner,width))*np.exp2(rng.integers(-12,13,size=(inner,width)))
        for layout in ['CC','CF','FC','FF']:
            a=np.array(left,order=layout[0]);b=np.array(right,order=layout[1])
            expected=a.dot(b)
            identifier=f'{rows}x{inner}x{width}-{layout}'
            path=directory/(identifier+'.json.gz')
            with gzip.open(path,'wt')as stream:json.dump({'id':identifier,'shape':[rows,inner,width],
                'layout':layout,'left':a.tolist(),'right':b.tolist(),'expected':expected.tolist()},stream,separators=(',',':'))
            manifest.append({'id':identifier,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    print('Native GEMM fixtures',rows,width,len(manifest),flush=True)
write_json(directory/'manifest.json',manifest)
