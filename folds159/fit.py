"""Blind synthetic holes on measured surfaces. Never use output to own ink or overwrite input."""
from baseline import *
from scipy.sparse import diags,kron,eye
from scipy.sparse.linalg import spsolve
def lap(n):
 a=diags([-np.ones(n-1),np.ones(n)],[-1,0],shape=(n,n),format='csr')[1:]
 return a.T@a
def harmonic(values,known):
 h,w=known.shape
 M=(kron(lap(h),eye(w))+kron(eye(h),lap(w))).tocsr()
 ind=(~known).ravel();res=np.where(known,values,0).ravel()
 res[ind]=spsolve(M[ind,:][:,ind],-(M@res)[ind])
 return res.reshape(h,w)
def refine(img,base,known):
 # Match an entry into a dense band, penalize deviations from the interpolated branch.
 pts=np.indices(known.shape);sm=nd.gaussian_filter(img.astype(float),(.85,.85,.85))
 def sample(z):
  return nd.map_coordinates(sm,[*pts,28+z/9.6],order=1,mode='nearest')
 R=np.arange(-5,6)*9.6
 score=np.stack([(sample(base+i+9.6)-sample(base+i-28.8))/25-.5*(i/22)**2 for i in R])
 prob=np.exp((score-score.max(0))/.65)
 delta=np.average(np.broadcast_to(R[:,None,None],prob.shape),weights=prob,axis=0)
 return base+np.where(known,0,nd.gaussian_filter(delta,1))
def case(k):
 m=load(k)
 img=np.load(k+'_density.npz')['profiles']
 z=np.load(k+'_choice.npz');t=z['t'].astype(float)
 # geometry-only test set, both diagonal choices meet 35-degree, grade and score support, no ink threshold.
 ok=z['geom']&np.isfinite(t)
 reg=np.indices(ok.shape)
 res=[];arr={}
 for n in (20,40):
  tab=reg[0]//n%2+2*(reg[1]//n%2)
  estim=np.full((4,*t.shape),np.nan)
  for a in range(4):
   test=(tab==a)&ok;train=(tab!=a)&ok
   extrap=t[tuple(nd.distance_transform_edt(~train,return_distances=False,return_indices=True))]
   smooth=harmonic(t,train);adjust=refine(img,smooth,train)
   estim[:,test]=np.stack([np.zeros_like(t),extrap,smooth,adjust])[:,test]
  # metrics computed on identical vertices, plus central half of each withheld square.
  inner=np.all((reg%n>=n//4)&(reg%n<n-n//4),axis=0)
  for a,mask in [('all',ok),('middle',ok&inner)]:
   diff=abs(estim[:,mask]-t[mask]);assert np.isfinite(diff).all()
   stats=np.column_stack([np.median(diff,1),np.mean(diff,1),np.percentile(diff,90,axis=1),(diff>60).sum(1),(diff<=19.2).sum(1)])
   res.append(dict(width_mm=.048*n,selection=a,N=int(mask.sum()),results=stats.round(3).tolist()))
   print(k,res[-1],flush=True)
  arr[str(n)]=estim.astype('f')
 support=nd.distance_transform_edt(~ok)
 smooth=harmonic(t,ok);adjust=refine(img,smooth,ok)
 # No extrapolation is accepted into a reading. Preserve a separate prediction.
 np.savez_compressed(k+'_fit.npz',**arr,support=support.astype('f'),smooth=smooth.astype('f'),adjust=adjust.astype('f'),ok=ok)
 return res
if __name__=='__main__':
 json.dump(dict(models=['July mesh','nearest observed displacement','harmonic','harmonic + CT'],metrics=['median um','MAE um','p90 um','gt60','within19.2'],results={k:case(k) for k in ['lower','control']}),open('fit.json','w'),indent=1)
