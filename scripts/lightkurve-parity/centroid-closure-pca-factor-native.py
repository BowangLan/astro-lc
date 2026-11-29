"""Independent same-input LU/QR controls for fbpca's tall and wide branches."""
import hashlib
import inspect
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from reference import ROOT,write_json
import fbpca
import numpy as np
import scipy
from scipy.linalg import lu,qr,lapack
rng=np.random.default_rng(0x5043414C55)
cases=[]
for m,n in [(40,5),(28,5),(473,5),(29,5),(512,18),(816,18),(8,5),(9,5)]:
 for i in range(3):
  a=rng.normal(size=(m,n));pl,u=lu(a,permute_l=True);q,r=qr(a,mode='economic')
  cases.append({'id':f'normal-{m}x{n}-{i}','input':a,'lu':pl,'luU':u,'qrQ':q,'qrR':r})
write_json(ROOT/'.cache/lightkurve-parity/pca-factor-native.json',{'metadata':{'numpy':np.__version__,'scipy':scipy.__version__,'fbpcaSourceSha256':hashlib.sha256(Path(inspect.getfile(fbpca)).read_bytes()).hexdigest()},'cases':cases})

write_json(ROOT/"apps/web/tests/fixtures/pca-lu-closure-reference.json", {"metadata": {"numpy":np.__version__,"scipy":scipy.__version__,"seed":0x5043414C55}, "cases":[{"id":c["id"],"input":c["input"],"expected":c["lu"]}for c in cases if c["id"].endswith("-0")]})

qr_cases=[]
for c in cases:
 if len(c["input"])-len(c["input"][0])<64:continue
 packed,tau,_,_=lapack.dgeqrf(c["input"])
 explicit,_,_=lapack.dorgqr(packed,tau)
 assert np.array_equal(explicit,c["qrQ"])
 qr_cases.append({"id":c["id"],"input":c["input"],"packed":packed,"tau":tau,"q":explicit})
write_json(ROOT/".cache/lightkurve-parity/pca-qr-independent-native.json",qr_cases)
write_json(ROOT/"apps/web/tests/fixtures/pca-qr-closure-reference.json", {
 "metadata":{"numpy":np.__version__,"scipy":scipy.__version__,"seed":0x5043414C55},
 "cases":[{"id":c["id"],"input":c["input"],"expected":c["q"]}for c in qr_cases if c["id"].endswith("-0")]})
