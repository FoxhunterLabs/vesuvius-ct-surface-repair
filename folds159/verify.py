from baseline import *
from scipy.spatial import cKDTree
out={}
for a in ('upper','echo'):
 z=load(a)
 for b in ('control','lower'):
  q=load(b)
  dist=cKDTree(q['p'].reshape(-1,3)).query(z['p'].reshape(-1,3))[0]*2.4
  out[a+'_'+b]=dict(min_um=round(float(dist.min()),3),less_than_600=int((dist<600).sum()))
print(out)
for a in ('control','echo','upper','lower'):
 z=load(a);F=np.load(a+'_choice.npz');unanimous=F['hits']
 first=z['strict']&unanimous&(z['val']>=125)
 second=F['safe']&unanimous&F['bright']
 out[a]=dict(before=int(first.sum()),both=int((first&second).sum()),after=int(second.sum()),simple=int((F['same']&first).sum()),added=int((~z['strict']&F['safe']).sum()))
for a in ('known','fold'):
 dat=np.load(a+'.npz');raw=np.load(('control' if a=='known' else 'lower')+'_density.npz')
 m=load('control' if a=='known' else 'lower')
 yy=dat['y'];xx=dat['x']
 i,j=np.where((xx%1==0)&(yy%1==0))
 mesh=raw['profiles'][yy[i,j].astype(int)-m['y'].min(),xx[i,j].astype(int)-m['x'].min(),5:52].astype(float)
 val=dat['pooled'][:,i,j].T
 out[a]=dict(n=int(len(i)),corr_3d=round(float(np.corrcoef(mesh.ravel(),val.ravel())[0,1]),5),mae_3d=round(float(abs(mesh-val).mean()),4),studio={})
 sel=nd.map_coordinates(m['h'],[yy[16:112,16:112]-m['y'].min(),xx[16:112,16:112]-m['x'].min()],order=1)
 for file in sorted(Path('.').glob(a+'_*_*.npy')):
  Z=np.load(file).astype('d')
  out[a]['studio'][file.stem]=[round(float(Z.mean()),4),round(float(Z.max()),4),int((Z>=.5).sum()),round(float(np.corrcoef(Z.ravel(),sel.ravel())[0,1]),4)]
print(out)
json.dump(out,open('verify.json','w'),indent=1,allow_nan=False)
