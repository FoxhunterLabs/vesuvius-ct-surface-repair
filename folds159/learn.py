"""Experimental CT geometry regression. Trains only on the known passage and lower crop. No ink prediction as an input."""
from fit import *
from sklearn.ensemble import HistGradientBoostingRegressor
import hashlib
def features(img,base,nn,dist,mask):
 i,j=np.where(mask);b=base[mask]
 feats=[b,nn[mask]-b,dist[mask],abs(nn[mask]-b)]
 for width in [.65,1.8]:
  v=nd.gaussian_filter(img.astype('f'),(width,width,.6))
  for off in range(-10,11):
   feats.append(nd.map_coordinates(v,[i,j,28+b/9.6+off],order=1,mode='nearest'))
 return np.asarray(feats,'f').T
def dataset(k,n):
 f=np.load(k+'_fit.npz');z=np.load(k+'_choice.npz');img=np.load(k+'_density.npz')['profiles']
 ok=f['ok'];t=z['t'];Y,X=np.indices(ok.shape);tab=Y//n%2+2*(X//n%2)
 dst=np.min([np.where(tab==j,nd.distance_transform_edt(~(ok&(tab!=j))),1000) for j in range(4)],axis=0)
 _,nn,hm,ct=f[str(n)]
 v=features(img,hm,nn,dst,ok)
 return v,t[ok]-hm[ok],ok
def train():
 pairs=[dataset(k,n) for k in ('lower','control') for n in [20,40]]
 X=np.vstack([t[0] for t in pairs]);y=np.concatenate([t[1] for t in pairs]);print('training',X.shape,flush=True)
 model=HistGradientBoostingRegressor(loss='squared_error',learning_rate=.085,max_iter=125,max_leaf_nodes=23,min_samples_leaf=55,l2_regularization=50,early_stopping=False,random_state=159)
 model.fit(X,np.clip(y,-75,75))
 return model
def run(model,k):
 f=np.load(k+'_fit.npz');z=np.load(k+'_choice.npz');t=z['t']
 out={};save={}
 for n in [20,40]:
  v,y,ok=dataset(k,n)
  corr=np.clip(model.predict(v),-48,48);pr=f[str(n)][2].copy();pr[ok]+=corr;save[str(n)]=pr
  Y,X=np.indices(ok.shape);inner=(Y%n>=n//4)&(Y%n<n-n//4)&(X%n>=n//4)&(X%n<n-n//4)
  for reg,mask in [('all',ok),('middle',ok&inner)]:
   diff=np.abs(np.vstack((f[str(n)][:,mask],pr[mask]))-t[mask])
   summary=np.stack([np.mean(diff,1),np.median(diff,1),np.percentile(diff,90,axis=1),(diff>60).sum(1),(diff<=19.2).sum(1)],axis=1)
   # count blocks with a smaller mean absolute error, avoiding iid point assumptions
   block=(Y[mask]//n)*1000+X[mask]//n
   ix,rev,counts=np.unique(block,return_inverse=True,return_counts=True)
   gain=np.bincount(rev,weights=diff[2]-diff[4])/counts
   q=counts>=n*n*(.1 if reg=='middle' else .25)
   out[str(n)+'_'+reg]=dict(N=int(mask.sum()),scores=summary.round(4).tolist(),blocks=int(q.sum()),improved=int((gain[q]>0).sum()),median_gain=round(float(np.median(gain[q])),4))
   print(k,n,reg,out[str(n)+'_'+reg],flush=True)
 np.savez_compressed(k+'_oos.npz',**save)
 return out
if __name__=='__main__':
 m=train()
 out=dict(trained=['control','lower'],geometrically_separate_tests=['upper','echo'],model_order=['July','nearest','harmonic','CT entry gradient','CT regressor'],columns=['MAE um','median um','p90 um','gt60','within19.2'])
 for k in ['upper','echo']:
  import time
  for i in range(300):
   if Path(k+'_fit.npz').exists():break
   time.sleep(1)
  time.sleep(1)
  out[k]=run(m,k)
  json.dump(out,open('blind.json','w'),indent=1)
