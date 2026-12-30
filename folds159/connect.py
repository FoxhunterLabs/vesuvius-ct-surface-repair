"""Interleaved path controls between review crops. Sample a regular lattice on both meshes without ink information."""
from baseline import *
import tifffile as tf,subprocess,hashlib,io
from PIL import Image
out=Path('lattice.npz')
if not out.exists():
 meta=json.load(open(B/'download.json'))
 y,x=np.mgrid[336:3264:8,4304:7376:8]
 yy,xx=y*5//8+136,x*5//8+235
 a=[];b=[];checks=[]
 for ch,sha,shape,n in meta['files']:
  tmp=Path('sample_'+ch+'.npy')
  if not tmp.exists():
   print(ch,'fetch',flush=True)
   buf=subprocess.run(['curl','-fsSL','--retry','3','--max-time','150',meta['root']+ch+'.tif'],stdout=subprocess.PIPE,check=True).stdout
   assert len(buf)==n and hashlib.sha256(buf).hexdigest()==sha
   np.save(tmp,tf.imread(io.BytesIO(buf))[y,x])
   del buf
  a.append(np.load(tmp));f=Path('../focus130/tail/strip_'+ch+'.tif');b.append(tf.memmap(f)[yy,xx]);checks.append(hashlib.sha256(f.read_bytes()).hexdigest())
 g=np.asarray(Image.open('../focus130/tail/strip_grade.png'))[yy,xx]
 np.savez_compressed(out,J=np.stack(a,-1),D=np.stack(b,-1),g=g,x=x,y=y)
 json.dump(dict(July=meta,December_XYZ_SHA256=checks),open('lattice_sources.json','w'),indent=1)
