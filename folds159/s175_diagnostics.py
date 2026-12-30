import numpy as np,json,hashlib
from pathlib import Path
out={'experiment':'S175 diagnostic replay of cached S174 predictions','scope':'Development holdout, geometry reconstruction agreement not physical truth','regions':{},'warning':'Spatial checkerboard blocks can be correlated; bootstrap bands descriptive, not a calibrated independent confidence interval.'}
for region in ['upper','echo']:
 f=np.load(region+'_fit.npz');z=np.load(region+'_choice.npz'); pred=np.load(region+'_oos.npz')['40'];base=f['40'];truth=z['t'];ok=f['ok']
 y,x=np.indices(ok.shape)
 coords=np.where(ok)
 # original published numbers use buffer for upper; reflect exactly from compare.py
 n=40
 if region=='upper':
  # Want original independent 1mm buffer; inspect comparison.py for exact mask.
  pass
 a=np.abs(pred-truth)[ok];harm=np.abs(base[2]-truth)[ok];grad=np.abs(base[3]-truth)[ok];bih=np.abs(base[0]-truth)[ok]
 bcode=(y[ok]//40)*1000+x[ok]//40
 bids, inv,counts=np.unique(bcode,return_inverse=True,return_counts=True)
 quality=counts>=400
 mean_gain=np.bincount(inv,weights=harm-a)/counts
 out['regions'][region]={
  'positions':int(ok.sum()),'raw_model_mae_um':float(a.mean()),'raw_harmonic_mae_um':float(harm.mean()),
  'raw_model_vs_harmonic_pct_better':float((a<harm).mean()*100),
  'raw_model_worse_by_over_20um':int(np.sum(a-harm>20)),
  'raw_model_better_by_over_20um':int(np.sum(harm-a>20)),
  'severe_model_count_gt60':int(np.sum(a>60)),
  'severe_harmonic_count_gt60':int(np.sum(harm>60)),
  'severe_model_but_not_harmonic':int(np.sum((a>60)&(harm<=60))),
  'severe_harmonic_but_not_model':int(np.sum((harm>60)&(a<=60))),
  'qualifying_blocks':int(quality.sum()),'model_better_blocks_than_harmonic':int(np.sum(mean_gain[quality]>0)),
  'worst_qualifying_block_gains_um':sorted([round(float(v),4) for v in mean_gain[quality]])[:8],
  'model_gt60_positions':[(int(i),int(j)) for i,j in zip(coords[0][a>60][:20],coords[1][a>60][:20])]
 }
 print(region,out['regions'][region],flush=True)
Path('s175_diagnostics.json').write_text(json.dumps(out,indent=2))
