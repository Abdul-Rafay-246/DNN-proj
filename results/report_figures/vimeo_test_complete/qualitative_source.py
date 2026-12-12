"""Render five fixed-index test examples with frozen weights; verify frozen artifacts and saved quality scores.

Run from the project root after the main test comparison and statistical figure export.
Small cross-process FP32 differences are logged, with strict quality tolerances.
These short extra forward passes are for display only and are not new latency samples.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import hashlib
import json
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd
import torch
from src.course_experiment import make_methods, digest, final_policy_error, image_metrics
from src.pipeline import System
from src.adaptive import RoutingConfig, emitted_frame

root=Path.cwd(); run=root/'results/course_cpu/vimeo_test_frozen'; output=root/'results/report_figures/vimeo_test_complete'
meta=json.loads((run/'manifest.json').read_text()); assert meta['status']=='complete'
policy_path=root/'configs/adaptive_cpu_validated.json'; policy=json.loads(policy_path.read_text())
assert digest(policy_path)==meta['policy_sha256']
error=final_policy_error('vimeo_test',True,policy,digest(meta['arguments']['vfi']),digest(root/'results/uncertainty_tau.json'),digest(meta['arguments']['slim']),{name:digest(root/name) for name in policy['implementation_sha256']})
assert error is None,error
plan=json.loads((run/'qualitative_plan.json').read_text())
assert plan['indices']==[0,945,1890,2835,3781]
assert plan['selection']=='fixed evenly spaced cache indices; independent of scores'
cache=root/'data/processed/vimeo_test'
ids=json.loads((cache/'ids.json').read_text())['ids']
assert digest(cache/'ids.json')==meta['dataset_sha256']['ids.json']
frames=np.load(cache/'frames.npy',mmap_mode='r'); triplets=np.load(cache/'triplets.npy')
scores=pd.read_csv(run/'per_pair.csv').set_index(['case','method'])
torch.set_num_threads(4); cv2.setNumThreads(1); torch.manual_seed(0)
full=System(meta['arguments']['vfi'],device='cpu'); slim=System(meta['arguments']['slim'],device='cpu')
methods=make_methods(full,slim,RoutingConfig.load(policy_path))
names=['average','farneback','student','slim','adaptive']
labels=['Average','Farneback flow','Full student (raw)','Slim student (raw)','Adaptive emitted']
plt.rcParams.update({'pdf.fonttype':42,'font.size':10})
figure_manifest=json.loads((output/'figure_manifest.json').read_text())
extra=[]
checks=[]
for index in plan['indices']:
 a,g,b=triplets[index]
 left,gt,right=[np.array(frames[i],copy=True) for i in (a,g,b)]
 case=f'vimeo_test_s0_idx{index}'
 predictions={}
 for name in names:
  result=methods[name](left,right)
  predicted=emitted_frame(result,left)
  actual_hash=hashlib.sha256(np.ascontiguousarray(predicted).tobytes()).hexdigest()
  expected=scores.loc[(case,name)]
  metrics=image_metrics(predicted,gt,left,right)
  deltas={key:float(metrics[key]-expected[key]) for key in ['psnr','ssim','mae']}
  assert result['decision']==expected['decision'],(case,name,'decision')
  for key,tolerance in [('psnr',.001),('ssim',1e-5),('mae',1e-6)]:
   assert abs(deltas[key])<=tolerance,(case,name,key,deltas[key])
  if name in ['average','farneback']: assert actual_hash==expected['prediction_sha256']
  checks.append({'case':case,'method':name,'saved_sha256':expected['prediction_sha256'],
                 'rendered_sha256':actual_hash,'exact_hash_match':bool(actual_hash==expected['prediction_sha256']),
                 'metric_deltas_rendered_minus_saved':deltas,'tight_metric_check_passed':True})
  predictions[name]=predicted
 fig=plt.figure(figsize=(16,9),layout='constrained')
 grid=fig.add_gridspec(3,15)
 for number,(frame,title) in enumerate([(left,'Left input'),(gt,'True middle frame'),(right,'Right input')]):
  ax=fig.add_subplot(grid[0,number*5:(number+1)*5]); ax.imshow(frame); ax.set_title(title); ax.axis('off')
 error_axes=[]
 for number,(name,label) in enumerate(zip(names,labels)):
  predicted=predictions[name]
  ax=fig.add_subplot(grid[1,number*3:(number+1)*3]); ax.imshow(predicted)
  ax.set_title(f'{label}\n{scores.loc[(case,name),"psnr"]:.2f} dB'); ax.axis('off')
  error=np.abs(predicted.astype(np.float32)-gt.astype(np.float32)).mean(axis=2)/255
  ax=fig.add_subplot(grid[2,number*3:(number+1)*3]); heat=ax.imshow(error,cmap='magma',vmin=0,vmax=.10); error_axes.append(ax)
  ax.set_title('Mean absolute RGB error'); ax.axis('off')
 fig.colorbar(heat,ax=error_axes,shrink=.8,label='Mean absolute RGB error / 255',pad=.005)
 fig.suptitle(f'Fixed Vimeo test index {index}: {ids[index]}\nError maps share [0, 0.10] scale; larger errors saturate the display',fontsize=13)
 name=f'qualitative_test_idx{index:04d}'
 for extension in ['png','pdf']: fig.savefig(output/(name+'.'+extension),dpi=180,bbox_inches='tight')
 plt.close(fig)
 caption=(f'Test cache index {index}, ID {ids[index]}, chosen by fixed evenly spaced index rather than score. '
          'Top: endpoint inputs and real middle-frame target. Middle: average, Farneback, full raw student, slim raw student and frozen adaptive emitted output. '
          'Bottom: mean absolute RGB errors normalized to [0,1], using the same display range [0,0.10] for all methods, with higher values clipped in colour only. '
          'Titles use scores from the main test run. Display predictions were regenerated with the same frozen weights/configuration and checked against saved quality scores with tolerances of 0.001 dB PSNR, 1e-5 SSIM and 1e-6 MAE. Byte hashes and metric deltas are recorded in qualitative_checks.json; very small cross-process FP32 differences can change quantized pixel hashes without materially changing the displayed quality. '
          'These additional display passes are excluded from the recorded latency measurements. A fixed-index illustration is not a random sample or a failure-only selection.')
 extra.append({'name':name,'caption':caption})
 print('Rendered and verified saved quality scores:',case,flush=True)
source=output/'qualitative_source.py'
if Path(__file__).resolve()!=source.resolve(): shutil.copyfile(__file__,source)
(output/'qualitative_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
for path in [source,run/'qualitative_plan.json',policy_path,output/'qualitative_checks.json']:
 figure_manifest['sources'].append({'path':str(path.resolve()),'sha256':digest(path)})
figure_manifest['figures']+=extra
figure_manifest['notes'].append('Five additional qualitative figures use fixed cache indices [0,945,1890,2835,3781]. Their short quality-verification forward passes are solely for display and excluded from performance timing.')
(output/'figure_manifest.json').write_text(json.dumps(figure_manifest,indent=2)+'\n')
with (output/'CAPTIONS.md').open('a') as captions:
 captions.write('\n## Additional fixed-index qualitative comparisons\n\n')
 for item in extra: captions.write(f'### {item["name"]}\n\n{item["caption"]}\n\n')
print('Complete figure pack:',len(figure_manifest['figures']),'PNG/PDF pairs')
