"""Two triangulations of the same December strip. Cast signed normal rays at every July position, retaining separate winding branches. Angles and densities do not select the mapping."""
from baseline import *
from scipy.spatial import cKDTree
def subset(k):
 fn=Path(k+'_mesh.npz')
 if fn.exists():return np.load(fn)
 dec=np.load(B/'dec.npz');m=load(k)
 # Keep grid keys with enough halo to detect competitors. Can repeat from S158 plus dec.npz.
 y,x=dec[k+'_keys'].astype(int).T;good=(x>=m['dx'].min()-320)&(x<=m['dx'].max()+320)&(y>=m['dy'].min()-20)&(y<=m['dy'].max()+20)
 np.savez_compressed(fn,**{a:dec[k+'_'+a][good] for a in ['keys','points','grades','decimated']})
 return np.load(fn)
def cast(k,flip=False):
 mesh=subset(k);m=load(k);J=mesh['keys'].astype(int);Y,X=J.T
 sub=np.zeros((Y.max()+2,X.max()+2),dtype='i')-1;sub[Y,X]=np.arange(len(Y))
 dirs=([(0,0),(0,1),(1,0)],[(1,1),(1,0),(0,1)]) if flip else ([(0,0),(0,1),(1,1)],[(0,0),(1,1),(1,0)])
 ii=np.concatenate([np.array([sub[Y+u,X+v] for u,v in dr]).T for dr in dirs])
 ii=ii[ii.min(1)>=0];Q=mesh['points'].astype(float)*2.4;G=mesh['grades'];V=mesh['decimated']
 T=Q[ii];good=(G[ii].min(1)>0)&(np.linalg.norm(T-np.roll(T,1,axis=1),axis=2).max(1)<=180)
 T=T[good];ii=ii[good]
 mid=T.mean(1);rad=np.linalg.norm(T-mid[:,None],axis=2).max(1)
 tree=cKDTree(mid);A=T[:,0];E=T[:,1]-A;F=T[:,2]-A
 P=m['p'].reshape(-1,3)*2.4;N=m['normals'].reshape(-1,3)
 out=[];dist=140.
 for start in range(0,len(P),2000):
  b=tree.query_ball_point(P[start:start+2000],dist+rad.max(),workers=1,return_sorted=False)
  idx=np.repeat(np.arange(len(b))+start,[len(h) for h in b]);i=np.concatenate(b).astype(int)
  dot=lambda r,s:np.einsum('ij,ij->i',r,s)
  # prune triangles outside the possible hit cylinder before exact intersections
  delta=mid[i]-P[idx]; proj=dot(delta,N[idx])
  ok=(dot(delta,delta)-proj**2<=rad[i]**2+1e-5)&(abs(proj)<=dist+rad[i])
  idx=idx[ok];i=i[ok]
  u=P[idx]-A[i];a=np.cross(N[idx],F[i]);b=np.cross(u,E[i]);den=dot(a,E[i]);den[abs(den)<1e-7]=np.nan
  r=dot(a,u)/den;s=dot(b,N[idx])/den;t=dot(b,F[i])/den
  hit=(r>=-1e-8)&(s>=-1e-8)&(r+s<1.00000001)&(abs(t)<dist)
  w=np.c_[1-r-s,r,s][hit];g=ii[i[hit]]
  val=dot(w,V[g]);yx=np.einsum('ij,ijk->ik',w,J[g]);cs=den[hit]/np.linalg.norm(np.cross(E[i[hit]],F[i[hit]]),axis=1)
  out.append(np.c_[idx[hit],t[hit],yx,G[g].min(1),V[g].min(1),val,cs])
 rows=np.vstack(out)
 print(k,flip,len(rows),np.round(np.percentile(rows[:,7],[1,10,50,90,99]),3),flush=True)
 np.savez_compressed(k+'_rays'+str(int(flip))+'.npz',rows=rows.astype('f4'))
if __name__=='__main__':
 for k in ['lower','control','upper','echo']:
  for f in (False,True):cast(k,f)
