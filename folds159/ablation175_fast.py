"""S175 geometry-only ablation, compared with cached full-CT S174 predictions.
Development-set diagnostic: not independent validation.
"""
import os,time,json,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='3'
import numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from learn import dataset
out={'scope':'development_ablation_no_external_holdout','parameters':dict(loss='squared_error',learning_rate=.085,max_iter=125,max_leaf_nodes=23,min_samples_leaf=55,l2_regularization=50,early_stopping=False,random_state=159),'results':{}}
print('starting extraction',flush=True)
X,y=[],[]
for k in ('lower','control'):
 for n in (20,40):
  t=time.time();x,z,_=dataset(k,n);X.append(x[:,:4]);y.append(z);print('loaded',k,n,round(time.time()-t,1),flush=True)
X=np.vstack(X);y=np.concatenate(y)
model=HistGradientBoostingRegressor(**out['parameters']);t=time.time();model.fit(X,np.clip(y,-75,75));print('fit duration',round(time.time()-t,1),flush=True)
from scipy.spatial import cKDTree
from fit import load
train_xyz=np.concatenate([load(k)['p'].reshape(-1,3) for k in ('lower','control')])
tree=cKDTree(train_xyz)
for k in ('upper','echo'):
 t0=time.time();v,_,ok=dataset(k,40);print('test loaded',k,round(time.time()-t0,1),flush=True)
 f=np.load(k+'_fit.npz');z=np.load(k+'_choice.npz');base=f['40'][2][ok];truth=z['t'][ok]
 geom=base+np.clip(model.predict(v[:,:4]),-48,48)
 full=np.load(k+'_oos.npz')['40'][ok]
 da=np.abs(geom-truth);db=np.abs(full-truth)
 Y,C=np.indices(ok.shape);block=(Y[ok]//40)*1000+C[ok]//40
 _,idx,counts=np.unique(block,return_inverse=True,return_counts=True)
 q=counts>=400;gain=np.bincount(idx,weights=da-db)/counts
 out['results'][k]={'N':int(ok.sum()),'geometry_mae_um':float(da.mean()),'full_ct_mae_um':float(db.mean()),'ct_gain_mae_um':float((da-db).mean()),'geometry_gt60':int((da>60).sum()),'full_ct_gt60':int((db>60).sum()),'blocks':int(q.sum()),'ct_improved_blocks':int((gain[q]>0).sum()),'ct_worsened_blocks':int((gain[q]<0).sum()),'median_block_gain_um':float(np.median(gain[q]))}
 good=tree.query(load(k)['p'])[0]*2.4>1000
 keep=good[ok]; geom_b=da[keep]; full_b=db[keep]
 qblocks=block[keep]; _,bid_b,cnt_b=np.unique(qblocks,return_inverse=True,return_counts=True); q_b=cnt_b>=400
 gains_b=np.bincount(bid_b,weights=geom_b-full_b)/cnt_b
 out['results'][k]['buffered_1mm']={'N':int(keep.sum()),'geometry_mae_um':float(geom_b.mean()),'full_ct_mae_um':float(full_b.mean()),'ct_gain_mae_um':float((geom_b-full_b).mean()),'geometry_gt60':int((geom_b>60).sum()),'full_ct_gt60':int((full_b>60).sum()),'blocks':int(q_b.sum()),'ct_improved_blocks':int((gains_b[q_b]>0).sum()),'ct_worsened_blocks':int((gains_b[q_b]<0).sum())}
 Path('ablation175.json').write_text(json.dumps(out,indent=2));print('DONE',k,json.dumps(out['results'][k]),flush=True)
out['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
Path('ablation175.json').write_text(json.dumps(out,indent=2))
