"""Build the IEEE report, evidence figures and one executed analysis notebook.

Run from the repository root: venv/bin/python -B scripts/build_ieee_report.py
No Git commands, training, test inference or calibration fitting are performed.
The only inference is a fixed 1,000-sample QC VALIDATION reliability check.
Use --compile-only to rebuild the PDF from already generated assets.
"""
from __future__ import annotations
import argparse
import base64
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR','/tmp/dnn-report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'docs/report_assets'
FIGS=ROOT/'results/report_figures/vimeo_test_complete'
SOURCES={}

def source(path):
    path=ROOT/path if not Path(path).is_absolute() else Path(path)
    data=path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(data).hexdigest()
    return data

def read_json(path): return json.loads(source(path))
def read_csv(path):
    source(path)
    return pd.read_csv(ROOT/path)

def save(fig,name):
    fig.savefig(ASSETS/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(ASSETS/(name+'.png'),dpi=220,bbox_inches='tight')
    plt.close(fig)

def style():
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,
                         'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
                         'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,
                         'axes.spines.right':False,'lines.linewidth':1.3})

def reliability():
    destination=ASSETS/'qc_reliability_data.json'
    import torch
    sys.path.insert(0,str(ROOT))
    from src.datasets import open_split
    from src.qc_data import QCSynth
    from src.models.frame_qc import build_qc
    import cv2
    torch.set_num_threads(4);cv2.setNumThreads(1)
    calibration=read_json('results/qc/calibration.json')
    checkpoint=ROOT/'checkpoints'/calibration['model']/'best.pt'
    source(checkpoint)
    if destination.exists():
        old=read_json(destination)
        if old.get('checkpoint_sha256')==SOURCES[str(checkpoint.relative_to(ROOT))] and old.get('temperature')==calibration['temperature']:
            return old
    model=build_qc(pretrained=False).eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    ds=QCSynth(open_split('vimeo_val'),1000,fixed=True,base_seed=10000)
    logits=[];labels=[]
    with torch.no_grad():
        for offset in range(0,1000,32):
            batch=[ds[i] for i in range(offset,min(offset+32,1000))]
            logits.append(model(torch.stack([x for x,_ in batch])))
            labels.extend(y for _,y in batch)
    logits=torch.cat(logits); truth=torch.tensor(labels)
    result={'scope':'CPU validation-only reliability recomputation; no temperature fitting',
            'n':1000,'seed':10000,'temperature':calibration['temperature'],
            'checkpoint_sha256':SOURCES[str(checkpoint.relative_to(ROOT))]}
    for name,temperature in [('before',1.),('after',calibration['temperature'])]:
        probs=(logits/temperature).softmax(1);confidence,pred=probs.max(1)
        rows=[];ece=0.
        for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
            mask=(confidence>lo)&(confidence<=hi)
            if mask.any():
                accuracy=float((pred[mask]==truth[mask]).float().mean())
                c=float(confidence[mask].mean()); n=int(mask.sum())
                ece+=n/1000*abs(accuracy-c)
                rows.append({'lo':float(lo),'hi':float(hi),'confidence':c,'accuracy':accuracy,'n':n})
        result[name]={'ece':ece,'bins':rows,'accuracy':float((pred==truth).float().mean())}
    destination.write_text(json.dumps(result,indent=2)+'\n')
    source(destination)
    print('QC validation reliability recomputed:',result['before']['ece'],result['after']['ece'],flush=True)
    return result

def intervals(mask):
    positions=np.flatnonzero(mask)
    if not len(positions): return []
    groups=np.split(positions,np.flatnonzero(np.diff(positions)>1)+1)
    return [(int(a[0]),int(a[-1])+1) for a in groups if len(a)>100]

def extract_qualitative():
    path=FIGS/'qualitative_test_idx0000.png';source(path)
    image=np.asarray(Image.open(path).convert('RGB'))
    h,w=image.shape[:2]; rows=[];boxes=[]
    for fraction,expected in [(.25,3),(.56,5),(.87,5)]:
        y=int(h*fraction)
        spans=intervals((image[y].min(axis=1)<240))
        spans=[(a,b) for a,b in spans if b-a>w*.08]
        if len(spans)!=expected: raise ValueError(('qualitative image layout changed',fraction,spans))
        crops=[]
        for x0,x1 in spans:
            nonwhite=(image[:,x0:x1].min(axis=2)<240).mean(axis=1)>.6
            top=y;bottom=y
            while top>0 and nonwhite[top-1]: top-=1
            while bottom<h-1 and nonwhite[bottom+1]: bottom+=1
            box=[x0,top,x1,bottom+1]
            crops.append(image[top:bottom+1,x0:x1]);boxes.append(box)
        rows.append(crops)
    (ASSETS/'qualitative_crop_boxes.json').write_text(json.dumps({'source':str(path.relative_to(ROOT)),'boxes':boxes},indent=2)+'\n')
    fig=plt.figure(figsize=(7.16,3.9))
    for i,(im,title) in enumerate(zip(rows[0],['Left input','True middle','Right input'])):
        ax=fig.add_axes([.01+i*.333,.66,.31,.31]);ax.imshow(im);ax.set_title(title);ax.axis('off')
    raw=read_csv('results/course_cpu/vimeo_test_frozen/per_pair.csv')
    scores=raw[raw.case=='vimeo_test_s0_idx0'].set_index('method').psnr
    for i,(method,label) in enumerate([('average','Average'),('farneback','Farneback'),('student','Full student'),('slim','Slim student')]):
        ax=fig.add_axes([.01+i*.24,.34,.225,.26]);ax.imshow(rows[1][i]);ax.set_title(f'{label}: {scores[method]:.2f} dB');ax.axis('off')
        ax=fig.add_axes([.01+i*.24,.01,.225,.26]);ax.imshow(rows[2][i]);ax.set_title('Absolute RGB error');ax.axis('off')
    from matplotlib.cm import ScalarMappable
    bar=fig.add_axes([.974,.01,.012,.26]);fig.colorbar(ScalarMappable(cmap='magma',norm=plt.Normalize(0,.1)),cax=bar)
    save(fig,'qualitative')

def failure_gallery():
    cases=[('A: stripes',290,1,21.15,'flag'),('B: limbs',587,2,23.57,'flag'),
           ('C: overlay',254,3,24.48,'flag'),('D: new digits',58,4,25.03,'insert'),
           ('E: highlights',406,7,25.53,'flag')]
    fig,axes=plt.subplots(5,5,figsize=(7.16,5.1),gridspec_kw={'width_ratios':[.65,1,1,1,1]},layout='constrained')
    boxes=[(817,57,1205,280),(1218,57,1608,280),(14,305,403,529),(415,305,804,529)]
    for row,(label,idx,rank,psnr,decision) in enumerate(cases):
        path=Path(f'results/failure_cases/vimeo_val/fail_{rank:02d}_idx{idx}.png');source(path)
        im=Image.open(ROOT/path)
        axes[row,0].text(.05,.5,f'{label}\nID {idx}\n{psnr:.2f} dB\n{decision}',va='center',fontsize=8)
        axes[row,0].axis('off')
        for j,box in enumerate(boxes):
            axes[row,j+1].imshow(im.crop(box));axes[row,j+1].axis('off')
            if row==0: axes[row,j+1].set_title(['True middle','Raw prediction','Absolute error','Predicted scale'][j])
    save(fig,'failures')

def figures(data,ablation,eff,raw,qc,repair):
    labels=['Vimeo train','Vimeo val','Vimeo test','DAVIS shift','Skip k=3','SNU Hard','SNU Extreme']
    names=['vimeo_train','vimeo_val','vimeo_test','davis_test','skip_k3','snu_hard','snu_extreme']
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.35),sharey=True,layout='constrained')
    for ax,key,title in [(axes[0],'motion_px','Median motion (pixels)'),(axes[1],'motion_pct_diag','Median motion (% diagonal)')]:
        values=[data[k][key]['median'] for k in names]
        ax.barh(labels,values,color=['#087e8b']*3+['#c84b31']*4);ax.invert_yaxis();ax.set_xlabel(title);ax.grid(axis='x',alpha=.2)
    save(fig,'motion')
    names=['base','abl_loss_l1','abl_no_distill','abl_crop128','abl_no_aug']
    labels=['Baseline','L1 recipe','No KD','128 crop','No aug.']
    fig,axes=plt.subplots(1,3,figsize=(7.16,2.4),layout='constrained')
    for ax,metric,title in zip(axes,['val_psnr','val_ssim','val_lpips'],['PSNR (dB)','SSIM','LPIPS (lower better)']):
        for x,name in enumerate(names):
            values=ablation[ablation.config==name][metric]
            ax.errorbar(x,values.mean(),yerr=values.std(ddof=1),fmt='D',color='#087e8b',capsize=3)
            ax.scatter(x+np.linspace(-.12,.12,len(values)),values,s=12,color='#18334d',zorder=3)
        ax.set_xticks(range(5),labels,rotation=35,ha='right');ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
    save(fig,'ablations')
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.35),layout='constrained')
    modelrows=[]
    for index,(name,d) in enumerate(eff['models'].items()):
        modelrows.append({'id':chr(65+index),'name':name,'params':d['params_M'],
                         'psnr':d['val_fp16']['psnr'],'latency':d['latency']['1280x720_fp16']['median_ms'],
                         'gflops':d['gflops_448x256'],'memory':d['peak_mem_MB_720p_fp16']})
    md=pd.DataFrame(modelrows)
    for ax,cost,label in zip(axes,['params','latency'],['Parameters (M)','GPU 720p FP16 median (ms)']):
        q=md.psnr.to_numpy();c=md[cost].to_numpy()
        for i,row in md.iterrows():
            dominated=np.any((q>=row.psnr)&(c<=row[cost])&((q>row.psnr)|(c<row[cost])))
            ax.scatter(row[cost],row.psnr,marker='x' if dominated else 'o',color=plt.get_cmap('tab10')(i),s=28)
            offset={'B':(-18,10),'E':(8,0),'G':(4,-13),'D':(5,8),'I':(-8,-2)}.get(row.id,(3,3))
            leader={'arrowprops':{'arrowstyle':'-','color':'#888888','lw':.5}} if row.id in ['B','E','G'] else {}
            ax.annotate(row.id,(row[cost],row.psnr),xytext=offset,textcoords='offset points',fontsize=8,**leader)
        ax.set(xlabel=label,ylabel='Validation PSNR (dB)');ax.grid(alpha=.2)
    save(fig,'efficiency')
    md.to_csv(ASSETS/'efficiency.csv',index=False)
    methods=['duplicate','average','farneback','student','slim','student_policy','adaptive']
    short=['Duplicate','Average','Farneback','Full student','Slim student','Existing policy','Adaptive']
    fig,axes=plt.subplots(1,3,figsize=(7.16,2.5),sharey=True,layout='constrained')
    means=raw.groupby('method')[['psnr','ssim','latency_ms']].mean().reindex(methods)
    for ax,key,label in zip(axes,['psnr','ssim','latency_ms'],['PSNR (dB)','SSIM','CPU time (ms)']):
        for y,(_,row) in enumerate(means.iterrows()): ax.scatter(row[key],y,s=24,color=plt.get_cmap('tab10')(y))
        ax.set_xlabel(label);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(7),short);axes[0].invert_yaxis();save(fig,'cpu')
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.35),layout='constrained')
    full=raw[raw.method=='student'].set_index('case')
    policy=raw[raw.method=='student_policy'].set_index('case')
    axes[0].hexbin(full.u,full.mae,gridsize=28,mincnt=1,cmap='Blues',bins='log')
    for threshold,label in [(.012745370157063,'Flag'),(.0227713230997324,'Reject')]:
        axes[0].axvline(threshold,color='#c84b31',ls='--',linewidth=1)
        axes[0].text(threshold,.9*full.mae.max(),label,rotation=90,ha='right',fontsize=8)
    axes[0].set(xlabel='Mean predicted Laplace scale',ylabel='Actual mean absolute error',title='Risk ranking: Spearman = 0.918')
    rejected=policy[policy.decision=='reject']
    axes[1].scatter(full.loc[rejected.index].psnr,rejected.psnr,s=12,color='#c84b31',alpha=.7)
    axes[1].plot([5,40],[5,40],'--',color='grey')
    axes[1].set(xlabel='Raw neural PSNR (dB)',ylabel='Duplicate fallback PSNR (dB)',title='91 rejected pairs: all below diagonal')
    axes[1].grid(alpha=.2);save(fig,'rejection')
    summary=read_json('results/eval/summary.json')
    fig,ax=plt.subplots(figsize=(3.45,2.3),layout='constrained')
    for name,lab,color in [('average','Average','#929da6'),('teacher','RIFE reference','#d99544'),('student_final_s0','Full student','#087e8b')]:
        ax.plot(range(4),[summary[name+'__'+s]['psnr'] for s in ['vimeo_test','snu','davis_test','skip']], 'o-',label=lab,color=color)
    ax.set_xticks(range(4),['Vimeo\nID','SNU\nHard/Extreme','DAVIS\n(exposed)','Skip\nk=3']);ax.set_ylabel('Raw-output PSNR (dB)');ax.legend();ax.grid(alpha=.2);save(fig,'shift')
    rob=read_json('results/robustness_vimeo_val.json');stress=rob['stress']
    keys=[['blur@1','blur@2','blur@3'],['low_light@1.5','low_light@2.0','low_light@3.0'],
          ['jpeg@50','jpeg@20','jpeg@10'],['noise@0.02','noise@0.05','noise@0.1'],
          ['occlusion@0.125','occlusion@0.25','occlusion@0.3333333333333333'],
          ['brightness@1.1','brightness@1.25','brightness@1.5']]
    actual=list(stress)
    # Match by family/order: saved numeric spellings can differ across generators.
    families=['blur','low_light','jpeg','noise','occlusion','brightness']
    arrays=[];ratios=[]
    for family in families:
        familykeys=[k for k in actual if k.split('@')[0]==family]
        if not familykeys and family=='brightness': familykeys=[k for k in actual if 'bright' in k]
        if len(familykeys)!=3: raise ValueError(('stress family',family,familykeys))
        arrays.append([stress[k]['student']-stress['clean@None']['student'] for k in familykeys])
        ratios.append([stress[k]['u']/stress['clean@None']['u'] for k in familykeys])
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.8),layout='constrained')
    for ax,values,title,cmap in zip(axes,[arrays,ratios],['PSNR change from clean (dB)','Predicted-scale / clean scale'],['RdBu','RdBu_r']):
        values=np.array(values);heat=ax.imshow(values,aspect='auto',cmap=cmap)
        for y,x in np.ndindex(values.shape): ax.text(x,y,f'{values[y,x]:.2f}',ha='center',va='center',fontsize=8,color='white' if heat.norm(values[y,x])<.2 else 'black')
        ax.set_xticks(range(3),['Mild','Medium','Severe']);ax.set_yticks(range(6),['Blur','Low light','JPEG','Noise','Occlusion','Exposure']);ax.set_title(title);fig.colorbar(heat,ax=ax,shrink=.8)
    save(fig,'robustness')
    fig,axes=plt.subplots(1,3,figsize=(7.16,2.4),layout='constrained')
    sets=['val','test_id','shift_snu']
    for ax,key,target,title in zip(axes,['high_cost_recall','macro_f1','ece_after_T'],[.9,.75,.1],['High-cost recall','Macro-F1','ECE (lower better)']):
        values=[qc[s][key] for s in sets];ax.bar(range(3),values,color=['#087e8b','#507e9a','#c84b31']);ax.axhline(target,color='grey',ls='--',linewidth=1)
        for i,v in enumerate(values): ax.text(i,v+.025,f'{v:.3f}',ha='center',fontsize=8)
        ax.set_xticks(range(3),['Val','ID','Shift']);ax.set_ylim(0,1.13 if key!='ece_after_T' else .23);ax.set_title(title)
    save(fig,'qc_targets')
    rel=reliability();fig,ax=plt.subplots(figsize=(3.45,2.7),layout='constrained')
    for name,label in [('before','Before temperature'),('after','After fixed temperature')]:
        rows=rel[name]['bins'];ax.plot([r['confidence'] for r in rows],[r['accuracy'] for r in rows],'o-',label=label,markersize=3)
    ax.plot([0,1],[0,1],'--',color='grey');ax.set(xlabel='Mean confidence in bin',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1.04));ax.legend(loc='upper left');ax.grid(alpha=.2);save(fig,'reliability')
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.4),layout='constrained')
    classes=['Clean','Frozen','Blur','Codec','Glitch']
    for ax,key,title in zip(axes,['test_id','shift_snu'],['ID: 200 examples/class','Shift: 60 examples/class']):
        counts=np.asarray(qc[key]['confusion']);fraction=counts/counts.sum(1,keepdims=True)
        ax.imshow(fraction,vmin=0,vmax=1,cmap='Blues')
        for y,x in np.ndindex(counts.shape): ax.text(x,y,str(counts[y,x]),ha='center',va='center',color='white' if fraction[y,x]>.55 else 'black',fontsize=8)
        ax.set_xticks(range(5),classes,rotation=30,ha='right');ax.set_yticks(range(5),classes);ax.set(xlabel='Predicted',ylabel='True',title=title)
    save(fig,'qc_confusion')
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.4),layout='constrained')
    names=['original','uncertainty_veto_only','repair_veto_only','adaptive'];labels=['Original','Risk veto','Both guards','Full adaptive']
    repair=repair.set_index('policy').reindex(names)
    for ax,num,den,title in [(axes[0],'harmful_clean_edits','clean_frames','Harmful clean edits'),(axes[1],'improved_defects','defect_frames','Improved injected defects')]:
        values=repair[num]/repair[den];ax.bar(range(4),values,color=['#c84b31','#9aa7b2','#087e8b','#315f78'])
        for i,(_,r) in enumerate(repair.iterrows()):ax.text(i,values.iloc[i]+.035,f'{int(r[num])}/{int(r[den])}',ha='center',fontsize=8)
        ax.set_xticks(range(4),labels,rotation=25,ha='right');ax.set(ylim=(0,.85),title=title,ylabel='Fraction')
    save(fig,'preservation')
    demo=read_json('results/course_cpu/demo_explanation/explanation.json'); glitch=read_json('results/course_cpu/glitch_explanation/explanation.json')
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.5),layout='constrained')
    x=np.arange(2)
    axes[0].bar(x-.18,[demo['qc']['top_cam_probability_drop'],glitch['qc']['top_cam_probability_drop']],width=.36,label='Top-CAM masking',color='#087e8b')
    axes[0].bar(x+.18,[demo['qc']['random_probability_drop'],glitch['qc']['random_probability_drop']],width=.36,label='Random masking',color='#c84b31')
    axes[0].set_xticks(x,['Clean demo','Corrupt demo']);axes[0].set_ylabel('Explained-class probability drop');axes[0].legend()
    values=np.array(demo['vfi_sensitivity']['values']);heat=axes[1].imshow(values,cmap='magma')
    for y,x in np.ndindex(values.shape): axes[1].text(x,y,f'{values[y,x]:.3f}',ha='center',va='center',color='white' if values[y,x]<.02 else 'black',fontsize=8)
    axes[1].set(title='VFI input-tile intervention',xlabel='Input tile column',ylabel='Input tile row');fig.colorbar(heat,ax=axes[1],shrink=.8,label='Central output change');save(fig,'faithfulness')
    source('results/figures/qc_gradcam.png');im=Image.open(ROOT/'results/figures/qc_gradcam.png')
    fig,axes=plt.subplots(2,4,figsize=(7.16,3.0),layout='constrained')
    for row,(source_row,label) in enumerate([(1,'Frozen'),(4,'Glitch')]):
        y0=285 if source_row==1 else 1054
        for col,(x0,x1,title) in enumerate([(15,247,'Input'),(263,494,'Grad-CAM'),(510,742,'Input'),(758,989,'Grad-CAM')]):
            axes[row,col].imshow(im.crop((x0,y0,x1,y0+231)));axes[row,col].set_title(f'{label}: {title}');axes[row,col].axis('off')
    save(fig,'gradcam')
    fig,ax=plt.subplots(figsize=(3.45,2.55),layout='constrained');seconds=np.linspace(1,120,120)
    for w,h,label in [(640,360,'640 x 360'),(1280,720,'1280 x 720')]:
        ax.plot(seconds,3*(2*30*seconds-1)*w*h/1e9,label=label)
    ax.axhline(16,color='grey',ls='--',label='16 GB physical RAM');ax.set(xlabel='Clip duration at 30 FPS (s)',ylabel='Input + midpoint payload (GB)');ax.legend();ax.grid(alpha=.2);save(fig,'memory')
    extract_qualitative();failure_gallery()
    return md,rel

def tables(ablation,raw,eff_table,qc,rel):
    chunks=[]
    def macro(name,rows): chunks.append('\\newcommand{\\'+name+'}{%\n'+'\n'.join(rows)+'\n}\n')
    rows=[]
    labels={'base':'Baseline','abl_loss_l1':'L1 recipe','abl_no_distill':'No distillation','abl_crop128':'128-pixel crops','abl_no_aug':'No augmentation'}
    for name,label in labels.items():
        d=ablation[ablation.config==name]
        rows.append(label+' & '+str(len(d))+' & '+f'{d.val_psnr.mean():.3f} $\\pm$ {d.val_psnr.std(ddof=1):.3f}'+' & '+f'{d.val_ssim.mean():.4f} $\\pm$ {d.val_ssim.std(ddof=1):.4f}'+' & '+f'{d.val_lpips.mean():.4f} $\\pm$ {d.val_lpips.std(ddof=1):.4f}'+r' \\')
    macro('AblationRows',rows)
    names=['duplicate','average','farneback','student','slim','student_policy','adaptive','no_static','global_only','no_cut','no_uncertainty']
    labels=['Duplicate','Average','Farneback','Full raw','Slim raw','Existing policy','Adaptive','No static','Global-only','No cut','No uncertainty']
    m=raw.groupby('method')[['psnr','ssim','latency_ms','neural_calls']].mean();rows=[]
    for name,label in zip(names,labels):
        r=m.loc[name];rows.append(f'{label} & {r.psnr:.4f} & {r.ssim:.4f} & {r.latency_ms:.2f} & {r.neural_calls:.4f}'+r' \\')
    macro('CpuRows',rows)
    rows=[]
    for _,r in eff_table.iterrows(): rows.append(f'{r.id} & {r.params:.2f} & {r.gflops:.2f} & {r.psnr:.2f} & {r.latency:.2f} & {r.memory:.0f}'+r' \\')
    macro('EfficiencyRows',rows)
    rows=[]
    for loss,label in [('qc_ce','Weighted CE'),('qc_focal','Focal')]:
        seeds=[read_json(f'results/runs/{loss}_s{s}/metrics.json') for s in range(3)]
        values=[]
        for key in ['val_macro_f1','val_high_cost_recall','val_nll']:
            a=np.array([d[key] for d in seeds]);values.append(f'{a.mean():.4f} $\\pm$ {a.std(ddof=1):.4f}')
        rows.append(label+' & '+' & '.join(values)+r' \\')
    macro('QcSeedRows',rows)
    summary=read_json('results/eval/summary.json');rows=[]
    for split,label in [('vimeo_test','Vimeo ID'),('snu','SNU H/E'),('davis_test','DAVIS'),('skip','Skip $k=3$')]:
        d=summary['student_final_s0__'+split];t=summary['teacher__'+split]
        rows.append(f'{label} & {d["psnr"]:.2f} & {t["psnr"]:.2f} & {d["ssim"]:.3f} & {d["lpips"]:.3f}'+r' \\')
    macro('ShiftRows',rows)
    rows=[]
    for split,label in [('val','Validation'),('vimeo_test','Vimeo ID'),('snu','SNU H/E'),('davis_test','DAVIS'),('skip','Skip $k=3$')]:
        d=read_json('results/uncertainty/'+('vimeo_val' if split=='val' else split)+'.json')
        rows.append(f'{label} & {d["spearman_u_vs_mae"]:.3f} & {d["spearman_ensemble_vs_mae"]:.3f} & {d["calibration_ratio_observed_over_predicted_mae"]:.2f}'+r' \\')
    macro('UncertaintyRows',rows)
    (ASSETS/'tables.tex').write_text('% Generated from saved records; SD uses ddof=1.\n'+'\n'.join(chunks))


def notebook():
    """Execute ordinary Python analysis cells and save standard nbformat-4 outputs."""
    cells=[];counter=0;namespace={'__name__':'__main__'}
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text):
        nonlocal counter
        counter+=1;out=io.StringIO();outputs=[]
        def show(value):
            if isinstance(value,pd.DataFrame):
                outputs.append({'output_type':'display_data','metadata':{},'data':{'text/plain':[value.to_string()], 'text/html':[value.to_html(index=False)]}})
            else:
                outputs.append({'output_type':'display_data','metadata':{},'data':{'text/plain':[str(value)]}})
        def picture(relative):
            im=Image.open(ROOT/relative).convert('RGB');im.thumbnail((1300,900));b=io.BytesIO();im.save(b,format='PNG')
            outputs.append({'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(b.getvalue()).decode(),'text/plain':['<Saved evidence figure>']}})
        namespace.update(display=show,show_figure=picture)
        with redirect_stdout(out): exec(compile(text,'<course_analysis_cell>','exec'),namespace)
        if out.getvalue(): outputs.insert(0,{'output_type':'stream','name':'stdout','text':out.getvalue().splitlines(keepends=True)})
        cells.append({'cell_type':'code','execution_count':counter,'metadata':{},'source':text.splitlines(keepends=True),'outputs':outputs})
    md('# Spend, Preserve, or Review: executed evidence notebook\n\nThis single notebook supplies the data/baseline, ablation/efficiency, and robustness/calibration/failure analyses requested by the course brief. It reads saved evidence only: no Git, training, test inference, threshold fitting or locked-data access. Outputs were executed in order by `scripts/build_ieee_report.py`; all scalar and table outputs are real Python execution results. Historical training, shifted evaluation and synthetic confirmation remain separate from the fresh CPU midpoint test.')
    code("from pathlib import Path\nimport json\nimport pandas as pd\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/pipeline.py').exists())\n# In Jupyter, these are standard IPython display helpers.\ntry:\n    from IPython.display import display, Image as NotebookImage\n    def show_figure(relative):\n        display(NotebookImage(filename=str(ROOT/relative)))\nexcept ImportError:\n    pass  # The build runner supplies equivalent captured display helpers.\nprint('Repository:', ROOT.name)\n")
    md('## 1. Requirements, data and leakage\n\nPrimary: preserve valid originals. Secondary: find costly defects and support review. Third: bound compute and memory. QC classes are balanced by construction, so double weighting frozen/glitch is a cost choice, not an empirical prevalence correction. Vimeo source-group overlap with the official test must not be described as a new source-disjoint benchmark.')
    code("data=json.loads((ROOT/'results/data_analysis.json').read_text())\nrows=[{'split':k,'triplets':v['n_triplets_total'],'motion_px':v['motion_px']['median'],'motion_pct_diagonal':v['motion_pct_diag']['median']} for k,v in data.items()]\ndisplay(pd.DataFrame(rows))\naudit=json.loads((ROOT/'results/course_cpu/vimeo_test_frozen/test_inputs.json').read_text())\nprint(json.dumps(audit,indent=2))\nshow_figure('docs/report_assets/motion.png')")
    md('## 2. Baselines, four controlled ablations and independent training seeds\n\nFive recipes × seeds 0/1/2, common 1,500-step budget. The L1 recipe changes one conceptual factor (reconstruction recipe); removing both teacher-output and flow supervision changes the distillation factor. Error bars use sample SD (ddof=1), recomputed from per-run records. The final 5,000-step seed-0 student is a separate longer-budget result.')
    code("seeds=pd.read_csv(ROOT/'results/report_figures/vimeo_test_complete/training_seed_results.csv')\ndisplay(seeds.groupby('config')[['val_psnr','val_ssim','val_lpips']].agg(['mean','std','count']).reset_index())\nshow_figure('docs/report_assets/ablations.png')")
    md('## 3. Efficiency, Pareto dominance and fresh frozen test\n\nStructured depth/channel pruning and knowledge distillation are implemented; the slim head is a further measured variant. Sparse zeros in dense kernels do not guarantee speed. GPU measurements are archived; i3 CPU results are fresh, at 448×256. Timing covers 100 common pairs, quality all 3,782; timing repeats are not training seeds.')
    code("eff=pd.read_csv(ROOT/'docs/report_assets/efficiency.csv')\ndisplay(eff)\nshow_figure('docs/report_assets/efficiency.png')\nraw=pd.read_csv(ROOT/'results/course_cpu/vimeo_test_frozen/per_pair.csv')\nassert len(raw)==3782*11\nassert (raw.groupby('method').latency_ms.count()==100).all()\ndisplay(raw.groupby('method')[['psnr','ssim','latency_ms','neural_calls']].mean().reset_index())\nshow_figure('docs/report_assets/cpu.png')")
    md('## 4. Robustness, OOD and calibration\n\nInput corruptions keep the clean midpoint target, so low-light PSNR also includes photometric mismatch. SNU/DAVIS/skip numbers come from the original evaluation. DAVIS was exposed before locking; it is supporting evidence, not a pristine blind test. Fixed-temperature QC validation reliability was recomputed only for a legible diagram; no fitting occurred.')
    code("qc=json.loads((ROOT/'results/qc/qc_results_final.json').read_text())\ndisplay(pd.DataFrame([{'split':s,**{k:qc[s][k] for k in ['macro_f1','high_cost_recall','ece_before_T','ece_after_T','coverage_at_threshold','accuracy_of_accepted']}} for s in ['val','test_id','shift_snu']]))\nshow_figure('docs/report_assets/robustness.png')\nshow_figure('docs/report_assets/qc_targets.png')\nshow_figure('docs/report_assets/reliability.png')")
    md('## 5. Decision utility, source preservation and explanations\n\nRisk ranking is not the utility of the rejection action. All 91 duplicate fallbacks harmed midpoint PSNR relative to raw predictions. In three synthetic repair clips, guards removed 3/63 harmful clean edits but reduced improved defects from 6/9 to 3/9. Negative CAM deletion-versus-random gaps are retained; plausible heatmaps do not establish faithfulness.')
    code("analysis=json.loads((ROOT/'results/course_cpu/vimeo_test_frozen/test_analysis.json').read_text())\nprint('Rejected:',analysis['rejected_pairs'],'improved:',analysis['rejected_pairs_improved_vs_raw'],'worsened:',analysis['rejected_pairs_worsened_vs_raw'])\nprint('Adaptive calls avoided:',analysis['adaptive_neural_calls_avoided'])\ndisplay(pd.read_csv(ROOT/'results/report_figures/vimeo_test_complete/repair_pooled_counts.csv'))\nshow_figure('docs/report_assets/preservation.png')\nshow_figure('docs/report_assets/faithfulness.png')\nshow_figure('docs/report_assets/failures.png')")
    md('## 6. Reproducibility and remaining human deliverables\n\nRun `venv/bin/python -B scripts/build_ieee_report.py` from the root to regenerate the report assets and this executed notebook; `--compile-only` reuses saved assets. Full experiment commands are in `NEW_RUN.md`. Historical QC training uses `np.random.default_rng(None)` for nonfixed corruptions, so its exact augmentation stream is not controlled by global/worker seeds. Fixed QC validation/test samples have explicit per-example seeds. Saved checkpoints reproduce frozen evaluation, but exact QC retraining needs a future seeded-generator fix; CUDA training also allows nondeterministic kernels. Consult the report appendix for the model card, five cause/fix diagnoses and course coverage. Authors/contributions are deliberately placeholders. Team review, filling author/contribution placeholders, the live demo and individual viva remain human actions. The report has been condensed to 12 pages while retaining all 17 figures and 10 tables. This notebook does not certify authenticity of imported training logs or resolve data licensing.')
    result={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
            'language_info':{'name':'python','version':sys.version.split()[0]},
            'execution':{'method':'sequential Python execution with captured standard notebook outputs','training':False,'git_commands':False}},
            'nbformat':4,'nbformat_minor':5}
    for i,cell in enumerate(cells):cell['id']=f'analysis-{i:02d}'
    (ROOT/'docs/course_analysis.ipynb').write_text(json.dumps(result,indent=1)+'\n')
    print('Executed analysis notebook:',counter,'code cells',flush=True)


def compile_pdf():
    build=Path(tempfile.mkdtemp(prefix='dnn-ieee-report.'))
    env=os.environ.copy();env['TEXINPUTS']=str(ASSETS/'vendor')+os.pathsep+env.get('TEXINPUTS','')
    for n in range(3):
        r=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error',
                          '-output-directory='+str(build),'docs/ieee_report.tex'],cwd=ROOT,env=env,capture_output=True,text=True)
        (build/f'pass-{n+1}.txt').write_text(r.stdout+r.stderr)
        if r.returncode:
            print(r.stdout[-6000:]);raise RuntimeError(f'LaTeX failed; logs: {build}')
    import shutil
    shutil.copyfile(build/'ieee_report.pdf',ROOT/'docs/ieee_report.pdf')
    shutil.copyfile(build/'ieee_report.log',ASSETS/'latex_build.log')
    print('PDF:',ROOT/'docs/ieee_report.pdf','\nBuild logs:',build,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only',action='store_true')
    parser.add_argument('--assets-only',action='store_true')
    args=parser.parse_args();os.chdir(ROOT);ASSETS.mkdir(parents=True,exist_ok=True)
    if not args.compile_only:
        style()
        source(__file__)
        data=read_json('results/data_analysis.json')
        ablation=read_csv('results/report_figures/vimeo_test_complete/training_seed_results.csv')
        raw=read_csv('results/course_cpu/vimeo_test_frozen/per_pair.csv')
        meta=read_json('results/course_cpu/vimeo_test_frozen/manifest.json')
        assert meta['status']=='complete' and len(raw)==3782*11
        eff=read_json('results/efficiency.json');qc=read_json('results/qc/qc_results_final.json')
        repair=read_csv('results/report_figures/vimeo_test_complete/repair_pooled_counts.csv')
        md,rel=figures(data,ablation,eff,raw,qc,repair)
        tables(ablation,raw,md,qc,rel)
        notebook()
        # Also fingerprint the evidence behind prose and the executed analysis.
        for path in ['docs/ieee_report.tex','docs/course_analysis.ipynb',
                     'docs/AI341_DNN_Project F26.pdf','NEW_RUN.md',
                     'configs/student_base.yaml','configs/adaptive_cpu_validated.json',
                     'results/course_cpu/vimeo_test_frozen/test_analysis.json',
                     'results/course_cpu/vimeo_test_frozen/test_inputs.json',
                     'results/course_cpu/vimeo_test_frozen/timings.csv',
                     'results/uncertainty_tau.json','results/explain/vimeo_val.json',
                     'src/qc_data.py','src/models/frame_qc.py','src/models/student.py',
                     'src/losses.py','src/adaptive.py','src/train_vfi.py','src/train_qc.py',
                     'src/pipeline.py','scripts/efficiency.py']:
            source(path)
        for config in ['base','abl_loss_l1','abl_no_distill','abl_crop128','abl_no_aug',
                       'qc_ce','qc_focal']:
            for seed in range(3):source(f'results/runs/{config}_s{seed}/metrics.json')
        for name in ['final_s0','final_w075_s0','final_w05_s0','final_slim_w10_s0',
                     'final_slim_w075_s0','final_slim_w05_s0']:
            source(f'results/runs/{name}/metrics.json')
        (ASSETS/'evidence_manifest.json').write_text(json.dumps({'built_utc':datetime.now(timezone.utc).isoformat(),
           'sources':SOURCES,'scope':'saved historical/fresh CPU evidence; fixed QC validation reliability recomputation only; no training, Git or test inference'},indent=2)+'\n')
    if not args.assets_only:compile_pdf()

if __name__=='__main__':main()
