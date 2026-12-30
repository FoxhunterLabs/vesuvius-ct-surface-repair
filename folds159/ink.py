from pathlib import Path
import os,hashlib,numpy as np,sys,json,time
os.chdir(Path(__file__).resolve().parent)
work=Path('../studio_work').resolve()
sys.path[:0]=[str(work/'runtime'),str(work)]
from inference import load_model,torch
torch.set_num_threads(4)
model=load_model(work/'model.pt','cpu')
for key,i,sign in [('known',0,1),('fold',0,1),('known',0,-1),('fold',0,-1),('fold',-3,1),('fold',-10,1),('fold',13,1),('fold',-3,-1)]:
 file=Path(f'{key}_{i}_{sign}.npy')
 if file.exists():continue
 assert Path(key+".npz").exists()
 a=np.load(key+'.npz')['pooled'][23+i+sign*np.arange(8,-8,-1)]
 t=time.time()
 with torch.inference_mode():out=model(torch.from_numpy(a[None,None]).float().clamp_(0,200)/255.)[0,0,16:112,16:112].float().sigmoid().numpy()
 np.save(file,out)
 print(key,i,sign,hashlib.sha256(a.tobytes()).hexdigest(),np.round(np.percentile(out,[0,10,50,90,100]),4),round(time.time()-t,2),flush=True)
