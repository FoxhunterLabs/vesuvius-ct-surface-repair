"""Mean CT at +9.6 to +28.8 µm inside each proposal. Constant display stretch. Never labels text."""
from baseline import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
fig,axs=plt.subplots(2,4,figsize=(14.2,7.55),facecolor='#f6f7f3')
fig.subplots_adjust(left=.045,right=.968,top=.766,bottom=.137,hspace=.41,wspace=.06)
ink='#16384d';green='#087265'
def note(x,y,t,s=10,c=ink,b='normal'):fig.text(x,y,t,fontsize=s,color=c,weight=b)
note(.043,.94,'PHERC. PARIS. 4     /     SURFACE TEXTURE                      20260411134726     •     48 µm GRID     •     PRIVATE',11,green,'bold')
note(.043,.882,'Same CT volume, four ways of sampling the sheet',20,ink,'bold')
note(.043,.834,'Position and contrast are fixed within each row. The two middle panels estimate the missing squares. The right panel uses the reference depths.',10.6)
for i,k in enumerate(['upper','echo']):
 d=np.load(k+'_density.npz')['profiles'].astype(float)
 q=np.load(k+'_choice.npz');t=q['t'].astype(float)
 h=np.load('example/'+k+'/estimate.tifxyz/diagnostic.npz')
 j=h['estimated'];valid=j|h['observed']
 y,x=np.indices(t.shape)
 for ax,name,a,sel in zip(axs[i],['Partial surface','Harmonic fill','Learned CT correction','December reference'],[t,h['harmonic_um'],h['predicted_um'],t],[h['observed'],valid,valid,valid]):
  r=np.mean([nd.map_coordinates(d,[y,x,28+np.nan_to_num(a)/9.6+i0],order=1) for i0 in (1,2,3)],axis=0)
  ax.set_facecolor('#193b53')
  ax.imshow(np.where(sel,r,np.nan),vmin=48,vmax=155,cmap='gray',interpolation='nearest')
  ax.set_title(name,color=ink,loc='left',fontsize=11,fontweight='bold',pad=5)
  ax.set_xticks([]);ax.set_yticks([])
  if ax==axs[i,0]:ax.set_ylabel(['Upper crop','Echo crop'][i],color=ink,fontsize=10,fontweight='bold')
  for s in ax.spines.values():s.set_visible(False)
note(.044,.085,'Blue denotes missing or excluded support. Grayscale shows mean X-ray density at +9.6, +19.2 and +28.8 µm along the July normal. No ink predictions are displayed.',9.6)
note(.044,.044,'Test views only     •     Vesuvius Challenge, EduceLab, Institut de France, July and December community reconstructions',9.8,green,'bold')
fig.savefig('Texture.png',dpi=140)
