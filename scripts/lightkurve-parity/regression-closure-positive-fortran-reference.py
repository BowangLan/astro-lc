"""Independent alpha=1,beta=0 Fortran DGEMM fixtures for current SVD compositions."""
import gzip,hashlib,json,platform
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg.blas import dgemm
from reference import ROOT,write_json,clean
cache=ROOT/'.cache/lightkurve-parity';directory=cache/'positive-fortran-gemm';directory.mkdir(exist_ok=True)
actual_path=cache/'pca-general-svd/composition-gemm-inputs.json';actual=json.loads(actual_path.read_text())
shapes=sorted({(len(c['left']),len(c['right']),len(c['right'][0]))for c in actual['cases']})
future=set()
future.update([(399,4,4),(400,4,4),(4,4,399),(4,4,400),(130,7,7),(131,7,7),(7,7,130),(7,7,131)])
for rows in [65,66,67,68,127,128,129,255,256,257,473,512,513]:
 for rank in [1,2,3,4,5,6,7,8,16,18]:future.add((rows,rank,rank))
for rank in [2,3,4,5,6,8,16,18]:
 for width in [6,12,29,37,60,136,512,816]:
  if width>=rank:future.add((rank,rank,width))
rng=np.random.default_rng(0x504f534647454d4d);cases=[]
for shape in shapes:
 for group in ['normal','positive','scaled','cancellation']:
  for trial in range(4):cases.append((shape,group,trial,True))
for shape in sorted(future-set(shapes)):cases.append((shape,'normal',0,False))
manifest=[]
for shape,group,trial,current in cases:
 rows,inner,width=shape;left=rng.normal(size=(rows,inner));right=rng.normal(size=(inner,width))
 if group=='positive':left=np.abs(left);right=np.abs(right)
 elif group=='scaled':left=np.ldexp(left,rng.integers(-24,25,size=left.shape));right=np.ldexp(right,rng.integers(-24,25,size=right.shape))
 elif group=='cancellation':left=1e8+left*1e-5;right=np.where(np.indices(right.shape)[0]%2,-1.,1.)+right*1e-12
 expected={};layouts=[]
 for a_order,b_order in [('C','C'),('C','F'),('F','C'),('F','F')]:
  result=dgemm(alpha=1,a=np.array(left,order=a_order),b=np.array(right,order=b_order),beta=0)
  sha=hashlib.sha256(np.asarray(result,dtype='<f8',order='C').tobytes()).hexdigest();expected[sha]=result
  layouts.append({'left':a_order,'right':b_order,'output':'F','sha256':sha})
 identity=f'{rows}x{inner}x{width}-{group}-{trial}';path=directory/(identity+'.json.gz')
 payload={'id':identity,'shape':shape,'currentDomain':current,'left':left,'right':right,'expected':expected,'layouts':layouts}
 with gzip.open(path,'wt')as stream:json.dump(clean(payload),stream,separators=(',',':'))
 manifest.append({'id':identity,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
write_json(directory/'manifest.json',{'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'actualOperandsSha256':hashlib.sha256(actual_path.read_bytes()).hexdigest(),
 'nativeRuntime':{'numpyVersion':np.__version__,'scipyVersion':scipy.__version__,
                  'platform':platform.platform(),
                  'scipyBlas':scipy.show_config(mode='dicts')['Build Dependencies']['blas']},
 'currentShapes':shapes,'cases':manifest})
print('Positive Fortran fixtures',len(manifest),len(shapes))
