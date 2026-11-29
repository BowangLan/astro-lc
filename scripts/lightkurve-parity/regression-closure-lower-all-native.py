"""Native forward solves for every cached unique SFF first/final normal system."""
import ctypes,ctypes.util,gzip,hashlib,json
from pathlib import Path
import numpy as np
from reference import ROOT,write_json

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
cache=ROOT/'.cache/lightkurve-parity';manifest_path=cache/'lu-all-actual/manifest.json';manifest=json.loads(manifest_path.read_text())
lib=ctypes.CDLL(ctypes.util.find_library('Accelerate'));I=ctypes.c_int;D=ctypes.c_double;P=ctypes.POINTER(D)
trsm=lib.cblas_dtrsm;trsm.argtypes=[I,I,I,I,I,I,I,D,P,I,P,I]
results=[]
for system in manifest['systems']:
 path=ROOT/system['path']
 if digest(path)!=system['sha256']:raise ValueError('Stale native system')
 x=json.load(gzip.open(path,'rt'));a=np.array(x['nativeDgesvLu'],order='F');b=np.asarray(x['target']).copy();n=len(b)
 for column,pivot in enumerate(x['nativeDgesvPivots']):b[[column,pivot]]=b[[pivot,column]]
 permuted=b.copy()
 trsm(102,141,122,111,132,n,1,1.,a.ctypes.data_as(P),n,b.ctypes.data_as(P),n)
 lower=b.copy()
 trsm(102,141,121,111,131,n,1,1.,a.ctypes.data_as(P),n,b.ctypes.data_as(P),n)
 if not np.array_equal(b,np.asarray(x['nativeCoefficients'])):raise ValueError(f'Native triangular composition differs:{system["tupleSha256"]}')
 results.append({'tupleSha256':system['tupleSha256'],'n':n,'systemSha256':system['sha256'],
  'permuted':permuted,'lowerExpected':lower,'nativeCompositionExact':True})
 if len(results)%50==0:print('Native forward cases',len(results),flush=True)
write_json(cache/'lu-all-actual/lower-native.json',{'schemaVersion':1,'generatorSha256':digest(__file__),
 'nativeManifestSha256':digest(manifest_path),'results':results})
print('Native forward cases',len(results))
