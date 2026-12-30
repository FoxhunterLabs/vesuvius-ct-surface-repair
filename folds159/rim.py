"""Additional matched interior test. Approximate the VC inpaint objective with SciPy, not a run of the Ceres program."""
from fit import *
from scipy.optimize import minimize
from scipy.spatial import cKDTree
def inpaint(T,missing):
 P=np.stack([harmonic(q,~missing) for q in T.transpose(2,0,1)],-1)
 lengths=[]
 for ax in range(2):
  lengths.extend(np.linalg.norm(np.diff(T,axis=ax),axis=2)[nd.maximum_filter1d(missing.astype(int),2,axis=ax).take(range(1,T.shape[ax]),axis=ax)==0].tolist())
 unit=np.median(lengths);Q=P.copy()
 def cost(v):
  Q[missing]=v.reshape(-1,3)
  G=np.zeros_like(Q);total=0.
  for u,w in [(Q,G),(Q.swapaxes(0,1),G.swapaxes(0,1))]:
   E=np.diff(u,axis=0);r=np.linalg.norm(E,axis=2).clip(1e-9)
   h=E/r[...,None];l=r/unit;below=l<1
   f=np.maximum(l,1/l)-1
   g=(f*np.where(below,-unit/r**2,1/unit))[...,None]*h
   c=np.sum(h[:-1]*h[1:],axis=2);a=(c-1)[...,None]
   g[:-1]+=a*(h[1:]-c[...,None]*h[:-1])/r[:-1,:,None]
   g[1:]+=a*(h[:-1]-c[...,None]*h[1:])/r[1:,:,None]
   w[1:]+=g;w[:-1]-=g
   total+=np.sum(f**2)+np.sum(a**2)
  return total*.5,G[missing].ravel()
 res=minimize(cost,P[missing].ravel(),method='L-BFGS-B',jac=True,options={'maxiter':250,'ftol':1e-10,'gtol':1e-7})
 Q[missing]=res.x.reshape(-1,3)
 return P,Q,res
def main():
 out={}
 train=np.concatenate([load(k)['p'].reshape(-1,3) for k in ('lower','control')]);tree=cKDTree(train)
 for k in ['upper','echo']:
  m=load(k);good=tree.query(m['p'])[0]*2.4>1000
  z=np.load(k+'_choice.npz');t=z['t'];ok=z['geom'];f=np.load(k+'_fit.npz')
  P=m['p']*2.4;N=m['normals']
  for n in [20,40]:
   o=np.load(k+'_oos.npz')[str(n)]
   rows=[];allerr=[]
   for y in range(n,len(ok)-n-1,n):
    for x in range(n,ok.shape[1]-n-1,n):
     sl=np.s_[y-2:y+n+2,x-2:x+n+2]
     if not (ok[sl]&good[sl]).all():continue
     target=P[sl]+N[sl]*t[sl][...,None]
     missing=np.zeros(target.shape[:2],bool);missing[2:-2,2:-2]=True
     a,b,r=inpaint(target,missing)
     scores=[np.linalg.norm((u-target)[missing],axis=1) for u in (a,b)]
     for u in [f[str(n)][2],o]:scores.append(abs((u[sl]-t[sl])[missing]))
     E=np.array(scores);allerr.append(E)
     rows.append([x,y,int(r.nit),bool(r.success),*np.round(E.mean(1),4)])
   if allerr:
    E=np.hstack(allerr); avg=np.stack([i.mean(1) for i in allerr])
    out[k+str(n)]=dict(blocks=len(rows),solved=sum(int(row[3]) for row in rows),N=E.shape[1],means=E.mean(1).round(4).tolist(),gt60=(E>60).sum(1).tolist(),wins=(avg>avg[:,-1:]).sum(0).tolist(),rows=rows)
    print(k,n,{u:v for u,v in out[k+str(n)].items() if u!='rows'},flush=True)
   else:print(k,n,'no complete tiles',flush=True)
 json.dump(dict(methods=['harmonic xyz','VC-style objective SciPy','harmonic depth','CT regression'],regions=out),open('rim.json','w'),indent=1)
if __name__=='__main__':main()
