from fit import *
for k in ['lower','control']:
 f=np.load(k+'_fit.npz');Z=np.load(k+'_choice.npz');img=np.load(k+'_density.npz')['profiles']
 t=Z['t'].astype('d');ok=f['ok']
 for n in (20,40):
  a,b,c,d=f[str(n)];e=abs(c-t);r=abs(d-t);spread=abs(c-b)
  reg=np.indices(ok.shape)
  tab=reg[0]//n%2+2*(reg[1]//n%2)
  dist=np.min(np.stack([np.where(tab==i,nd.distance_transform_edt(~((tab!=i)&ok)),1000) for i in range(4)]),0)
  print(k,n,'Δmae, excess miss@60, gained@19.2, size')
  for s in [ok,spread<=20,spread<=10,dist<=5,dist<=10,abs(d-c)<10,(dist<=6)&(spread<=15),(dist<=10)&(spread<=24),(dist<=5)&(spread<=9.6)&(abs(d-c)<12),(dist<=7)&(spread<=12)&(abs(d-c)<14)]:
   m=s&ok;print(np.round((r[m]-e[m]).sum()/ok.sum(),3),int((r[m]>60).sum()-(e[m]>60).sum()),int((r[m]<=19.2).sum()-(e[m]<=19.2).sum()),m.sum())
