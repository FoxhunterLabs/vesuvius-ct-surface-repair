"""Check phase coherence on a 0.384 mm grid. No ink input. A continuous phase is necessary but not sufficient for sheet identity."""
from baseline import *
A=np.load('lattice.npz');z,yc,xc=np.loadtxt('../december159/centre.txt').T
g,J,D,x,y=[A[u] for u in ['g','J','D','x','y']]
def phase(a,dx=0,dy=0):
 u,v,w=np.moveaxis(a,-1,0)
 return np.arctan2(v+.5-np.interp((w+.5)/4,z,yc)*4-dy,u+.5-np.interp((w+.5)/4,z,xc)*4-dx)
def wrap(u):return ((u/(2*np.pi)+.5)%1)-.5
out={}
for off in [0,100,-100]:
 a,b=phase(J,off,-off),phase(D,off,-off)
 good=(g>=2)&(J.min(2)>0)&(D.min(2)>0)
 delta=abs(wrap(a-b))
 for limit in [.1,.125,.2]:
  ok=good&(delta<limit)
  L,count=nd.label(ok);big=np.bincount(L.ravel())[1:].argmax()+1
  mi={}
  for k in ['control','echo','upper','lower']:
   q=load(k);u=(x>=q['x'].min())&(x<=q['x'].max())&(y>=q['y'].min())&(y<=q['y'].max())
   mi[k]=[int(m.sum()) for m in [u,u&good,u&(L==big)]]
  out[str(off)+'_'+str(limit)]=dict(sites=g.size,good=int(good.sum()),within=int(ok.sum()),p=np.percentile(delta[good],[50,95,99,100]).round(5).tolist(),largest=int((L==big).sum()),regions=mi)
  if limit==.125: print(off,out[str(off)+'_'+str(limit)],flush=True)
json.dump(out,open('checkgrid.json','w'),indent=1)
