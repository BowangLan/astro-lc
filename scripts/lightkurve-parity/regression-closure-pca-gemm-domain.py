"""Independent GEMM fixtures spanning all PCA workflow shapes and extra ranks."""
import gzip
import hashlib
import json
import numpy as np
from reference import ROOT, write_json

cache=ROOT/'.cache/lightkurve-parity'
directory=cache/'regression-closure-pca-gemm-domain'
directory.mkdir(exist_ok=True)
audit=json.loads((cache/'pld-prestage-audit/manifest.json').read_text())
workflow_shapes=set()
extra_shapes=set()
source_shapes=set()
for path in audit:
    item=json.loads(open(path).read());rows=item['expected']['time']['length']
    for stage in item['stages']:
        width=stage['input']['length']//rows
        rank=len(stage['vectors'])
        source_shapes.add((rows,width,rank))
        for count in {rank,1,8}:
            block=min(count,width)+2
            if block>=rows/1.25 or block>=width/1.25:continue
            shapes={(rows,width,block),(block,rows,width)}
            if rows>=width:shapes.add((rows,block,block))
            (workflow_shapes if count==rank else extra_shapes).update(shapes)
rng=np.random.default_rng(0x504341444f4d4149)
manifest=[]
for index,(rows,inner,width) in enumerate(sorted(workflow_shapes|extra_shapes)):
    left=rng.normal(size=(rows,inner))*np.exp2(rng.integers(-8,9,size=(rows,inner)))
    right=rng.normal(size=(inner,width))*np.exp2(rng.integers(-8,9,size=(inner,width)))
    for layout in ['CC','CF','FC','FF']:
        a=np.array(left,order=layout[0]);b=np.array(right,order=layout[1]);result=a.dot(b)
        identifier=f'{rows}x{inner}x{width}-{layout}';path=directory/(identifier+'.json.gz')
        with gzip.open(path,'wt')as stream:json.dump({'id':identifier,'shape':[rows,inner,width],'layout':layout,
            'workflowShape':(rows,inner,width) in workflow_shapes,'left':a.tolist(),'right':b.tolist(),'expected':result.tolist()},stream,separators=(',',':'))
        manifest.append({'id':identifier,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if index%10==0:print('PCA-domain shapes',index+1,len(workflow_shapes|extra_shapes),flush=True)
write_json(directory/'manifest.json',manifest)
write_json(directory/'domain.json',{'sourcePcaShapes':sorted(source_shapes),'workflowGemmShapes':sorted(workflow_shapes),
    'additionalRankGemmShapes':sorted(extra_shapes-workflow_shapes),'fixtures':len(manifest)})
