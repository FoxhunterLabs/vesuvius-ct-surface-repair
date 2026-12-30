"""Independent geometry integrity checks across held-out squares. Restrict to grid points more than 1 mm from every training vertex."""
from baseline import *
from scipy.spatial import cKDTree
import tifffile
def read(p):
 return np.stack([tifffile.imread(p/(k+'.tif')) for k in 'xyz'],-1).astype(float)
out={}
train=cKDTree(np.concatenate([load(k)['p'].reshape(-1,3) for k in ('control','lower')]))
for k in ['upper','echo']:
 m=load(k);J=m['p'];P=Path('example')/k
 partial=read(P/'partial.tifxyz');ref=read(P/'reference.tifxyz');est=read(P/'estimate.tifxyz')
 mask=np.load(P/'profiles.npz')['mask']
 assert np.array_equal(est[partial[...,0]>0],partial[partial[...,0]>0])
 assert np.all(est[ref[...,0]<0]==-1)
 q=np.load(k+'_choice.npz');safe=train.query(J)[0]*2.4>1000
 out[k]=dict(demo_n=int(mask.sum()),demo_mae_um=round(float((np.linalg.norm((est-ref)[mask],axis=1)*2.4).mean()),6))
 for n in [20,40]:
  Y,X=np.indices(mask.shape)
  M=np.load(k+'_oos.npz')[str(n)]
  fit=np.load(k+'_fit.npz');ok=fit['ok'];t=q['t'];hm=fit[str(n)][2]
  ids=Y//n%2+2*(X//n%2);anchor=ids[len(Y)//2,Y.shape[1]//2]
  if n==20:
   assert np.array_equal(mask,(ids==anchor)&ok)
   d=np.linalg.norm((J+M[...,None]*m['normals']/2.4-est)[mask],axis=1)*2.4
   out[k]['demo_vs_unrounded_95_um']=round(float(np.percentile(d,95)),5)
  scores=[]
  for a in [hm,M,t]:
   lengths=[];folds=0;ntri=0
   for i in range(4):
    select=(ids==i)&ok
    S=J*2.4+m['normals']*np.where(select,a,t)[...,None]
    for axis in [0,1]:
     u,v=(np.s_[:-1,:],np.s_[1:,:]) if axis==0 else (np.s_[:,:-1],np.s_[:,1:])
     lab=(select[u]|select[v])&ok[u]&ok[v]&safe[u]&safe[v]
     lengths.append(np.linalg.norm((S[u]-S[v])[lab],axis=1))
    triples=((np.s_[:-1,:-1],np.s_[:-1,1:],np.s_[1:,:-1]), (np.s_[1:,1:],np.s_[1:,:-1],np.s_[:-1,1:]))
    for u,v,w in triples:
     tr=(select[u]|select[v]|select[w])&ok[u]&ok[v]&ok[w]&safe[u]&safe[v]&safe[w]
     area=np.cross((S[v]-S[u])[tr],(S[w]-S[u])[tr])
     folds+=int(np.sum((area*m['normals'][u][tr]).sum(1)<=0));ntri+=int(tr.sum())
   L=np.concatenate(lengths)
   scores.append(dict(edges=len(L),long=int((L>96).sum()),triangles=ntri,nonpositive=folds,p99_um=round(float(np.percentile(L,99)),3)))
  out[k][str(n)]=scores
 print(k,out[k],flush=True)
json.dump(out,open('validation.json','w'),indent=1)
