import os,numpy as np,scipy.ndimage as nd,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
B=Path('../tschu145');d=np.load(B/'nearest.npz');src=np.load(B/'src.npz')
def load(k='lower'):
 m=np.load('../probes145/'+k+'.npz')
 keep=m['keep'];sl=nd.find_objects(keep.astype(int))[0];assert keep[sl].all()
 v=keep[sl].shape
 def field(a):return d[k+'_'+a].reshape(v+((-1,) if a=='xyz' else ()))
 y,x=np.indices(v)+src[k+'_offset'][:,None,None]+np.array([u.start for u in sl])[:,None,None]
 p=src[k][sl].astype(float);normals=np.cross(np.gradient(src[k].astype(float),axis=1),np.gradient(src[k].astype(float),axis=0))[sl];normals/=np.linalg.norm(normals,axis=2)[...,None]
 grade,D,alt,dy,dx,val,q=map(field,'g d other y x val xyz'.split())
 h=np.load(B/'hecate_alt.npz')[k][sl];orig=np.load(B/'hecate.npz')[k][sl];valid=np.isfinite(h)&np.isfinite(orig)
 near=m['pred'].min(0)[:,abs(m['offsets'])<=19.21].max(1).reshape(v)
 span=lambda t:nd.maximum_filter(t,3)-nd.minimum_filter(t,3)
 crit=[valid,grade>=2,D<60,alt-D>24,(span(dy)<=4)&(span(dx)<=4),val>0]
 strict=np.logical_and.reduce(crit)
 return locals()
if __name__=='__main__':
 for k in ['lower','control','upper','echo']:
  z=load(k);globals().update(z)
  print(k,x.min(),x.max(),y.min(),y.max(),np.bincount(grade.ravel()), np.percentile(D,[0,10,25,50,75,90,100]),np.percentile(val,[0,10,50,75,90,99,100]))
  print('raw rejects',[(~i).sum() for i in crit],'passing sequential',[i.sum() for i in np.logical_and.accumulate(crit)])
  for g in (1,2,3):
   if (grade==g).any():print(g,[(ii&(grade==g)).sum() for ii in [valid,D<60,val>0,val>=125,near>=80,h>=127.5]],'y',np.percentile(dy[grade==g],[0,50,100]),'x',np.percentile(dx[grade==g],[0,50,100]))
