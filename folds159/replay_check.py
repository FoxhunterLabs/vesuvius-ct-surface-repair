"""Check numeric results and exercise external-facing API from cached inputs in this archive."""
from pathlib import Path
import subprocess,sys, tempfile, os, json
os.chdir(Path(__file__).resolve().parent)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
import numpy as np,tifffile as tf
def run(*args):subprocess.run([sys.executable,*args],check=True)
cached=json.load(open('blind.json'))
run('learn.py')
now=json.load(open('blind.json'))
for k in ['upper','echo']:
 for what in cached[k]:
  assert np.allclose(now[k][what]['scores'],cached[k][what]['scores'],rtol=.001,atol=.001),(k,what)
run('comparison.py');run('validate.py')
with tempfile.TemporaryDirectory() as f:
 a='example/upper/'
 output=Path(f)/'estimate.tifxyz'
 run('mesh.py','--apply',a+'base.tifxyz',a+'partial.tifxyz',a+'profiles.npz',str(output))
 for key in 'xyz':
  x=tf.imread(output/(key+'.tif'));y=tf.imread(a+'estimate.tifxyz/'+key+'.tif')
  assert np.allclose(x,y,atol=.05,rtol=0)
print('PASS: two-region regression replay, recorded mesh checks, upper CLI reconstruction')
