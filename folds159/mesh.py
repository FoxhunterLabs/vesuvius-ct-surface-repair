"""Local, private, experimental geometry repair. Only modifies the requested masked holes.
Run python mesh.py --help for the input contract. Each directory must be a new destination."""
import sys,os
from pathlib import Path
here=Path(__file__).resolve().parent
wd=Path.cwd()
from learn import *
import argparse,tifffile as tf
def save(path,P,mask,scale=(.05,.05)):
 path=Path(path);path.mkdir(parents=True,exist_ok=False)
 Q=np.where(mask[...,None],P,-1).astype('f')
 for i,c in enumerate('xyz'):tf.imwrite(path/(c+'.tif'),Q[...,i],metadata=None)
 good=Q[mask].astype(float);assert len(good)
 meta=dict(format="tifxyz",type="seg",scale=list(scale),uuid=path.stem,bbox=[good.min(0).tolist(),good.max(0).tolist()])
 json.dump(meta,open(path/'meta.json','w'),indent=1)
def read(path):
 return np.stack([tf.imread(path/(k+'.tif')) for k in 'xyz'],axis=2).astype(float),json.load(open(path/'meta.json'))['scale']
def run(P,n,obs,mask,img,model):
 ok=np.isfinite(obs)
 assert img.shape==(*obs.shape,57) and np.isfinite(img).all()
 assert not np.any(ok&mask) and mask.any() and ok.any()
 assert np.isfinite(P).all() and np.min(P)>0 and np.allclose(np.linalg.norm(n,axis=2),1,atol=.0001)
 dist,nn=nd.distance_transform_edt(~ok,return_indices=True)
 sm=harmonic(obs.astype(float),ok)
 d=features(img,sm,obs[tuple(nn)],dist,mask)
 cor=np.clip(model.predict(d),-48,48)
 z=sm.copy();z[mask]+=cor
 return P+z[...,None]*n/2.4,sm,z,dist
def example(k,folder,model):
 v=load(k);u=np.load(k+'_choice.npz');img=np.load(k+'_density.npz')['profiles']
 t=u['t'];ok=u['geom']&np.isfinite(t);J=v['p'];n=v['normals']
 it,jt=np.indices(t.shape)
 # Use the single checkerboard fold covering the predetermined XY figure center.
 tab=(it//20)%2+2*((jt//20)%2);test=ok&(tab==tab[len(tab)//2,tab.shape[1]//2]);train=ok&~test
 D=J+t[...,None]*n/2.4
 folder.mkdir(exist_ok=False,parents=True)
 save(folder/'base.tifxyz',J,np.ones_like(ok))
 save(folder/'partial.tifxyz',D,train)
 save(folder/'reference.tifxyz',D,ok)
 np.savez_compressed(folder/'profiles.npz',profiles=img,normals=n,mask=test)
 make(folder/'base.tifxyz',folder/'partial.tifxyz',folder/'profiles.npz',folder/'estimate.tifxyz',model)
 pred,_=read(folder/'estimate.tifxyz');partial,_=read(folder/'partial.tifxyz')
 assert np.array_equal(pred[train],partial[train]) and np.all(pred[~ok]==-1)
 print(k,int(test.sum()),float(np.mean(np.linalg.norm((D-pred)[test],axis=1)*2.4)),flush=True)
def make(base,partial,profiles,out,model):
 J,scale=read(base);D,s2=read(partial);data=np.load(profiles);n=data['normals'];test=data['mask'].astype(bool)
 assert J.shape==D.shape==n.shape and np.allclose(scale,s2) and np.allclose(scale,[.05,.05],atol=1e-6)
 ok=D.min(2)>0
 depth=((D-J)*n).sum(2)*2.4
 if (np.linalg.norm(D-J-depth[...,None]*n/2.4,axis=2)[ok]*2.4>1).any():raise ValueError('Reproject the observed points to the July normals first.')
 if np.max(abs(depth[ok]))>140.1:raise ValueError('Observed offsets must be inside the tested depth range')
 P,s,z,dist=run(J,n,np.where(ok,depth,np.nan),test,data['profiles'],model)
 P[ok]=D[ok]
 save(out,P,ok|test,scale)
 np.savez_compressed(out/'diagnostic.npz',estimated=test,observed=ok,harmonic_um=s,predicted_um=z,distance_sites=dist)
if __name__=='__main__':
 p=argparse.ArgumentParser(description='Estimate masked depth on coindexed April 2.4 µm tifxyz patches. Examples are validation artifacts, never title evidence.')
 p.add_argument('--demo',help='Write two held-out examples into a new directory')
 p.add_argument('--apply',nargs=4,metavar=('BASE','PARTIAL','PROFILES','OUT'),help='Base and partial tifxyz folders on aligned July grid plus NPZ with profiles, normals and mask. See README.')
 a=p.parse_args()
 if bool(a.apply)==bool(a.demo):p.error('choose exactly one mode')
 model=train()
 if a.demo:
  root=wd/a.demo;root.mkdir(parents=True,exist_ok=False)
  for k in ['upper','echo']:example(k,root/k,model)
 else:make(*[wd/x for x in a.apply],model)
