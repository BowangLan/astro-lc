"""Independent DNRM2 corpus for the reconstructed QR norm arithmetic."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from reference import ROOT,write_json
import numpy as np
from scipy.linalg.blas import dnrm2
rng=np.random.default_rng(0x4E524D32);cases=[]
for n in [*range(1,66),127,128,129,255,256,257,471,472,473,474,511,512,513,514,798,799,800,801,802,803,814,815,816,817,818,819,1023,1024,1025]:
 for trial in range(8):
  v=rng.normal(size=n)
  if trial>=4:v=np.ldexp(v,int(rng.integers(-400,401)))
  cases.append({'id':f'{n}-{trial}','values':v,'expected':dnrm2(v)})
write_json(ROOT/'.cache/lightkurve-parity/pca-norm-native-independent.json',cases)
print(len(cases))
