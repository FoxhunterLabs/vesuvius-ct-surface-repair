"""Fetch native XY slices without optimizing position on any model result."""
from sections import *
cases=['upper','echo','control','lower']
for key in cases:
 f=Path(key+'_xy.npz')
 if f.exists():continue
 m=load(key);ix=tuple(i//2 for i in m['x'].shape)
 X,Y,Z=np.rint(m['p'][ix]).astype(int)
 x0=X//128-5;y0=Y//128-5
 keys=[(Z//128,y0+y,x0+x) for x in range(11) for y in range(11)]
 print(key,X,Y,Z,len(keys),flush=True)
 arr=np.zeros((11*128,11*128),'u1')
 def get(k):
  z,y,x=k;loc='/'.join(map(str,k))
  path=Path('../aranke/cache')/('0_'+'_'.join(map(str,k)))
  buf=path.read_bytes() if path.exists() else subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','55',root+loc])
  assert len(buf)==128**3
  a,b=(y-y0)*128,(x-x0)*128
  arr[a:a+128,b:b+128]=np.frombuffer(buf,'u1').reshape(128,128,128)[Z%128]
  return loc,hashlib.sha256(buf).hexdigest()
 with cf.ThreadPoolExecutor(9) as pool: hashes=dict(pool.map(get,keys))
 json.dump(dict(root=root,hashes=hashes),open(key+'_xy.json','w'),indent=1)
 np.savez_compressed(f,ct=arr,origin=np.array([x0*128,y0*128,Z]))
