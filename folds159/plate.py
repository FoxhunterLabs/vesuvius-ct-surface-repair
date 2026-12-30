"""Show actual April XY, and displacements where the selected fold was masked."""
from baseline import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tifffile
from matplotlib.collections import LineCollection
def read(path):return np.stack([tifffile.imread(path/(i+'.tif')) for i in 'xyz'],axis=-1)
def cross(P,ok,test,z):
 # Plane intersections along the two triangles per quadrilateral
 ids=np.arange(ok.size).reshape(ok.shape);A=ids[:-1,:-1].ravel()
 I=np.vstack([np.c_[A,A+1,A+ok.shape[1]+1],np.c_[A,A+ok.shape[1]+1,A+ok.shape[1]]]);I=I[ok.ravel()[I].all(1)]
 T=P.reshape(-1,3)[I]
 m=(T[:,:,2].min(1)<=z)&(T[:,:,2].max(1)>z)
 V=T[m];U=np.roll(V,1,axis=1)
 F=(V[...,2]>z)!=(U[...,2]>z)
 a,b=V[F],U[F];xy=a[:,:2]+(b[:,:2]-a[:,:2])*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]
 return xy.reshape(-1,2,2),test.ravel()[I[m]].any(1)
fig=plt.figure(figsize=(14,9.1),facecolor='#f6f7f3')
dark='#123548';teal='#08685f';aqua='#4affdb';orange='#ffb246'
def tx(x,y,t,sz=10,weight='normal',c=dark):fig.text(x,y,t,fontsize=sz,color=c,weight=weight)
tx(.04,.95,'PHERC. PARIS. 4     /     SURFACE REPAIR                                     APRIL 2026     •     NATIVE XY SLICES     •     PRIVATE',11,'bold',teal)
tx(.04,.898,'How closely can we reconstruct a hidden section?',22,'bold')
tx(.04,.858,'One fold of 0.96 mm test squares was withheld. Colored lines cross a withheld vertex or its adjacent triangle. White lines use supplied geometry.',10.6)
for j,s in enumerate(['Harmonic interpolation','CT correction','December reference','Error on hidden sites']):tx(.04+j*.235,.803,s,12,'bold')
for i,k in enumerate(['upper','echo']):
 m=load(k);p=Path('example')/k
 u=np.load(p/'estimate.tifxyz/diagnostic.npz');test=u['estimated'];ok=u['observed']|test
 A=m['p']+u['harmonic_um'][...,None]*m['normals']/2.4
 C=read(p/'estimate.tifxyz');D=read(p/'reference.tifxyz')
 sl=np.load(k+'_xy.npz');x0,y0,z=sl['origin']
 data=sl['ct'];v=.517-i*.345
 for j,(pq,color) in enumerate([(A,orange),(C,aqua),(D,'#aad1ff')]):
  ax=fig.add_axes([.04+j*.235,v,.216,.265]);ax.set_axis_off()
  ax.imshow(data,cmap='gray',vmin=20,vmax=165,interpolation='lanczos',extent=[x0-.5,x0+1407.5,y0+1407.5,y0-.5]);R,part=cross(pq,ok,test,z)
  ax.add_collection(LineCollection(R[~part],colors='#ffffff',linewidths=.76,alpha=.82))
  ax.add_collection(LineCollection(R[part],colors=color,linewidths=1.55))
  ax.plot([x0+80,x0+80+500/2.4],[y0+1310]*2,c='white',lw=2)
  ax.set_xlim(x0,x0+1408);ax.set_ylim(y0+1408,y0)
  print(k,j,np.sum(part),len(R))
 ax=fig.add_axes([.745,v,.213,.265]);ax.set_facecolor('#143446')
 err=np.linalg.norm(C-D,axis=2)*2.4
 im=ax.imshow(np.where(test,err,np.nan),cmap='magma',vmin=0,vmax=60,interpolation='nearest')
 ax.set_xticks([]);ax.set_yticks([])
 for s in ax.spines.values():s.set_visible(False)
 mae=lambda a:np.linalg.norm(a-D,axis=2)[test].mean()*2.4
 tx(.04,v-.024,('Upper candidate' if i==0 else 'Known echo')+f'     /     z = {z:,}     •     {test.sum():,} masked sites     •     patch mean error {mae(A):.2f} → {mae(C):.2f} µm',10,'bold',teal)
 tx(.746,v-.024,'Black  0 µm     /     Cream  ≥60 µm',9)
tx(.04,.087,'XY scale bars show 0.5 mm. Each section is centered on the July crop midpoint. The error map covers the entire crop. Dark blue is outside the test mask.',10)
tx(.04,.055,'Reference depths derive from a second reconstruction of the same scan. A close fit cannot verify the physical sheet or establish writing.',10)
tx(.04,.023,'July mesh and December strip 023 by Forrest and the Vesuvius community   •   Vesuvius Challenge, EduceLab and Institut de France',9,'bold',teal)
fig.savefig('Surface-check.png',dpi=135)
