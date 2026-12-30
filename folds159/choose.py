from baseline import *
names=['control','echo','upper','lower']
def anchor():
 m=load('control')
 return np.array([round(float(np.median((m[a]-.625*m[a[-1]])[m['strict']]))) for a in ['dx','dy']])
def assign(k,m,center,flip):
 rows=np.load(k+'_rays'+str(int(flip))+'.npz')['rows'].astype(float)
 idx,t,y,x,g,v,s,c=rows.T;idx=idx.astype(int)
 offset=x-m['x'].ravel()[idx]*.625-center[0]
 offy=y-m['y'].ravel()[idx]*.625-center[1]
 # Nearest triangle on the tested winding, with no selection on score.
 ok=(abs(offset)<=60)&(abs(offy)<=30)
 j=np.flatnonzero(ok);j=j[np.argsort(abs(t[j]),kind='stable')]
 z=np.unique(idx[j],return_index=True)[1];j=j[z]
 shape=m['x'].shape
 res=np.full((m['x'].size,9),np.nan)
 dt=np.full(m['x'].size,140.);np.minimum.at(dt,idx[~ok],abs(t[~ok]))
 res[idx[j]]=np.c_[rows[j,1:],offset[j],dt[idx[j]]]
 return np.moveaxis(res.reshape(*shape,9),-1,0)
def scan(k,center):
 m=load(k)
 A=assign(k,m,center,0);C=assign(k,m,center,1)
 t,y,x,g,v,s,c,offset,alt=A
 agree=(abs(t-C[0])<=9.6)&(abs(x-C[2])<1)&(abs(y-C[1])<1)
 geom=agree.copy()
 for r in (A,C):
  geom &= (r[3]>=2)&(r[6]<=-np.cos(np.deg2rad(35)))&(r[4]>0)
 # Enforce continuous projections locally even as support fragments.
 def span(a):return nd.maximum_filter(np.nan_to_num(a,nan=-1e6),3)-nd.minimum_filter(np.nan_to_num(a,nan=1e6),3)
 geom &= (span(x)<=4)&(span(y)<=4)
 depth=np.maximum(abs(t),abs(C[0]))
 near=geom&(depth<60)&m['valid']
 safe=near&(np.minimum(alt,C[-1])-depth>24)
 same=(abs(m['dx']-m['x']*.625-center[0])<=60)&(abs(m['dy']-m['y']*.625-center[1])<=30)
 old=m['strict'];h=m['h'];near3=m['near'];hits=(h>=127.5)&(near3>=80);bright=(s>=125)&(C[5]>=125)
 def count(mask):return int(mask.sum())
 def big(mask):
  a,b=nd.label(mask);return int(np.bincount(a.ravel())[1:].max(initial=0))
 def stats(b):return [count(b),count(b&hits),count(b&hits&bright),big(b&hits&bright)]
 o=dict(old=count(old),legacy4=count(old&hits&(m['val']>=125)),same=count(same&old),same4=count(same&old&hits&(m['val']>=125)),diag=count(agree),withinturn=stats(near),protected=stats(safe),added=stats(safe&~old),prior_kept=stats(safe&old),additional_3=stats(safe&~(old&same)),rival=stats(near&~safe),largest_valid=big(safe),offset=np.round(np.nanpercentile(offset,[0,1,50,99,100]),3).tolist(),stress=[])
 for lim in (40,60,80,100):
  for margin in (0,24,36):
   b=geom&(depth<lim)&m['valid']&(np.minimum(alt,C[-1])-depth>margin)
   o['stress'].append([lim,margin,*stats(b)])
 np.savez_compressed(k+'_choice.npz',t=t.astype('f'),alt=alt.astype('f'),s=s.astype('f'),c=c.astype('f'),x=x.astype('f'),y=y.astype('f'),same=same,safe=safe,near=near,geom=geom,bright=bright,hits=hits)
 print(k,o,flush=True)
 return o
if __name__=='__main__':
 cen=anchor();print('control intercept',cen)
 json.dump(dict(intercept=cen.tolist(),stats={k:scan(k,cen) for k in names}),open('choice.json','w'),indent=1)
