"""Additional verification. Exclude <1mm to training mesh vertices. Include a biharmonic baseline on the same holdouts."""
from fit import *
from scipy.spatial import cKDTree
def bihar(t,ok,M):
 j=(~ok).ravel()
 p=np.where(ok,t,0).ravel()
 p[j]=spsolve(M[j,:][:,j],-(M@p)[j])
 return p.reshape(ok.shape)
def main():
 train=np.concatenate([load(k)['p'].reshape(-1,3) for k in ('lower','control')])
 tree=cKDTree(train)
 out={}
 for k in ('upper','echo'):
  m=load(k);good=tree.query(m['p'])[0]*2.4>1000
  q=np.load(k+'_choice.npz');t=q['t'].astype(float)
  f=np.load(k+'_fit.npz');z=np.load(k+'_oos.npz');ok=f['ok']
  h,w=t.shape;Y,X=np.indices(t.shape)
  L=(kron(lap(h),eye(w))+kron(eye(h),lap(w))).tocsr()
  mat=L.T@L
  for n in [20,40]:
   tab=Y//n%2+2*(X//n%2)
   arr=np.zeros_like(t)
   for i in range(4):
    use=ok&(tab!=i);test=ok&(tab==i)
    arr[test]=bihar(t,use,mat)[test]
   M=np.concatenate([f[str(n)],arr[None],z[str(n)][None]])
   for name,b in [('all',ok),('buffer',ok&good)]:
    err=abs(M[:,b]-t[b]);assert np.isfinite(err).all()
    ix,bid,count=np.unique((Y[b]//n)*1000+X[b]//n,return_inverse=True,return_counts=True)
    sh=count>=n*n*.25
    stats=np.column_stack([err.mean(1),np.median(err,1),np.percentile(err,90,axis=1),(err>60).sum(1),(err<=19.2).sum(1)])
    gains=np.array([(np.bincount(bid,weights=j-err[-1])[sh]>0).sum() for j in err])
    out[k+'_'+str(n)+'_'+name]=dict(sites=int(b.sum()),blocks=int(sh.sum()),better_than_each=gains.tolist(),scores=stats.round(4).tolist())
    print(k,n,name,out[k+'_'+str(n)+'_'+name],flush=True)
 json.dump(dict(order=['July','nearest','harmonic','CT gradient','biharmonic','learned CT correction'],metrics=['MAE um','median um','90th um','over60','within19.2'],rows=out),open('comparison.json','w'),indent=1)
if __name__=='__main__':main()
