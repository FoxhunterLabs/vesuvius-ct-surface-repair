"""Sample each July vertex across depth, unthresholded April 9.6 µm pyramid. Do not interpolate in the flat chart."""
from sections import *
def build(k,level=2):
 target=Path(k+'_density.npz')
 if target.exists():return
 m=load(k);step=2**level;u=root[:-2]+str(level)+'/'
 a=m['p'];n=m['normals'];offs=np.arange(-112,113,4)
 xyz=a[:,:,None,:]+n[:,:,None,:]*offs[None,None,:,None]
 co=((xyz[...,::-1]-(step-1)/2)/step).reshape(-1,3)
 lo=np.floor(co).astype('i');code=np.array([1024**2,1024,1])
 keys=np.unique((lo//128)@code)
 parts=lo%128
 jobs=set(keys.tolist())
 boundary=lo[(parts==127).any(1)]
 for i in it.product([0,1],repeat=3):jobs.update(np.unique(((boundary+i)//128)@code).tolist())
 jobs=sorted(jobs)
 print('requested',k,len(jobs),flush=True)
 blocks=np.zeros((len(jobs),128**3),'u1')
 def get(b):
  k0=jobs[b];z=k0//1048576;y=k0//1024%1024;x=k0%1024
  loc=f'{z}/{y}/{x}';file=Path('../aranke/cache')/(f'{level}_{z}_{y}_{x}')
  raw=file.read_bytes() if file.exists() else subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','55',u+loc])
  assert len(raw)==128**3
  blocks[b]=np.frombuffer(raw,'u1')
  return loc,hashlib.sha256(raw).hexdigest()
 with cf.ThreadPoolExecutor(9) as pool:hashes=dict(pool.map(get,range(len(jobs))))
 print('read',k,flush=True)
 t=np.zeros(len(co));jobs=np.asarray(jobs)
 for ix in range(0,len(co),180000):
  sl=slice(ix,ix+180000);f=co[sl]-lo[sl]
  for delta in it.product([0,1],repeat=3):
   r=lo[sl]+delta;code0=(r//128)@code;j=np.searchsorted(jobs,code0);assert np.all(jobs[j]==code0)
   t[sl]+=blocks[j,(r%128)@np.array([16384,128,1])]*np.where(delta,f,1-f).prod(1)
 json.dump(dict(root=u,sha256=hashes),open(k+'_density.json','w'),indent=1)
 np.savez_compressed(target,profiles=np.rint(t.reshape(*a.shape[:2],-1)).astype('u1'),um=offs*2.4)
 print(k,len(jobs),np.percentile(t,[0,10,50,90,100]),flush=True)
if __name__=='__main__':
 build('lower')
 build('control')
