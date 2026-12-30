"""Sample April level-0 CT on the original July chart at 9.6 µm pitch. Keep native profiles and 4^3 voxel means for inference."""
from baseline import *
import itertools as it,concurrent.futures as cf,hashlib,subprocess
root='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0/'
def tile(k,u,v,label):
 out=Path(label+'.npz')
 if out.is_file():return
 m=load(k)
 y,x=np.indices((128,128))/5-64/5
 y+=v-m['y'].min();x+=u-m['x'].min()
 assert x.min()>2 and y.min()>2 and x.max()<m['x'].shape[1]-3 and y.max()<m['y'].shape[0]-3
 P=np.stack([nd.map_coordinates(a,[y,x],order=1) for a in m['p'].transpose(2,0,1)],axis=-1)
 n=np.cross(np.gradient(P,axis=1),np.gradient(P,axis=0));n/=np.linalg.norm(n,axis=-1,keepdims=True)
 L=np.arange(-23,24)
 points=(P[None]+n[None]*L[:,None,None,None]*4)[...,::-1]
 low=np.floor((points.min((0,1,2))-4)/128).astype(int);high=1+np.floor((points.max((0,1,2))+4)/128).astype(int)
 jobs=set()
 for delta in it.product([-3,3],repeat=3):
  ix=np.floor((points.reshape(-1,3)+delta)/128).astype(int);jobs.update(np.unique(ix@np.array([1048576,1024,1])).tolist())
 jobs=sorted((a//1048576,a//1024%1024,a%1024) for a in jobs)
 print(label,len(jobs),low,high,np.prod(high-low),flush=True)
 assert np.prod(high-low)<410
 vol=np.zeros((high-low)*128,'u1')
 def get(key):
  loc='/'.join(map(str,key));file=Path('../aranke/cache')/('0_'+'_'.join(map(str,key)))
  raw=file.read_bytes() if file.is_file() else subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','55',root+loc])
  assert len(raw)==128**3
  vol[tuple(slice(j,j+128) for j in (np.array(key)-low)*128)]=np.frombuffer(raw,'u1').reshape(128,128,128)
  return loc,hashlib.sha256(raw).hexdigest()
 with cf.ThreadPoolExecutor(9) as pool:hashes=dict(pool.map(get,jobs))
 print(label,'fetched',flush=True)
 def sample(a,pts):return nd.map_coordinates(a,np.moveaxis(pts-low*128,-1,0),order=1,output='f')
 # Uniform filter at half-sample shifts is equivalent to trilinear averaging at offsets ±1.5 and ±0.5
 pooled=sample(nd.uniform_filter(vol,size=4,origin=0,output='f'),points+.5)
 test=points[::8,::11,::11];avg=sum(sample(vol,test+a)/64. for a in it.product([-1.5,-.5,.5,1.5],repeat=3))
 err=abs(avg-pooled[::8,::11,::11]).max();assert err<.001,err
 ct=sample(vol,(P[None]+n[None]*np.arange(-92,93)[:,None,None,None])[...,::-1])
 json.dump(dict(root=root,hashes=hashes,max_delta=float(err),origin=[k,u,v]),open(label+'.json','w'),indent=1)
 np.savez_compressed(out,pooled=np.rint(pooled).astype('u1'),ct=np.rint(ct).astype('u1'),P=P,n=n,x=x+m['x'].min(),y=y+m['y'].min())
 print(label,'done',ct.mean(),err,flush=True)
if __name__=='__main__':
 tile('lower',7156,3036,'fold')
 tile('control',4883,421,'known')
