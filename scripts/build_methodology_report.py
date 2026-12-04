"""Build the separate methodology companion from code and saved run records.

Usage: venv/bin/python -B scripts/build_methodology_report.py
No Git, training, dataset access, accuracy evaluation, downloads or GPU are used.
A CPU zero-tensor forward pass checks student tensor shapes only.
The existing twelve-page IEEE report and its assets are left unchanged.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/methodology_assets'
sys.path.insert(0,str(ROOT))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    import torch
    import torchvision
    import yaml
    from src.models.student import StudentVFI,block_width
    from src.models.teacher import IFNet
    from src.models.frame_qc import build_qc
    from torchvision.models.mobilenetv3 import _mobilenet_v3_conf
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    protected={p:digest(ROOT/p) for p in ['docs/ieee_report.pdf','docs/ieee_report.tex','scripts/build_ieee_report.py']}
    torch.set_num_threads(4);torch.manual_seed(0)
    architecture=[]
    for head in ['full','slim']:
        for width in [1.,.75,.5]:
            m=StudentVFI(width,head=head)
            architecture.append({'head':head,'width':width,'channels':[block_width(i,width) for i in range(3)],
                                 'parameters':sum(p.numel() for p in m.parameters()),
                                 'parts':{n:sum(p.numel() for p in child.parameters()) for n,child in m.named_children()}})
    records={};model=StudentVFI().eval()
    for name,module in model.named_modules():
        if name in ['encode','block0.conv0','block0.convblock','block0.lastconv','block1.conv0','block2.conv0',
                    'refine.down','refine.body','refine.up']:
            module.register_forward_hook(lambda mod,args,result,key=name:records.update({key:list(result.shape)}))
    with torch.no_grad():out=model(torch.zeros(1,3,256,448),torch.zeros(1,3,256,448))
    assert list(out['pred'].shape)==[1,3,256,448]
    qc=build_qc(pretrained=False)
    conf,last=_mobilenet_v3_conf('mobilenet_v3_small',width_mult=1.)
    audit={'scope':'CPU geometry/parameter checks on randomly initialized models, not accuracy evaluation',
           'torch':torch.__version__,'torchvision':torchvision.__version__,'student_variants':architecture,
           'teacher_parameters':sum(p.numel() for p in IFNet().parameters()),
           'qc_parameters':sum(p.numel() for p in qc.parameters()),'zero_input_shapes':records,
           'qc_inverted_residuals':[vars(x) for x in conf],'qc_classifier_hidden':last}
    (OUT/'architecture_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    assert audit['qc_parameters']==1523413 and audit['teacher_parameters']==5664776
    chunks=[]
    def macro(name,rows):chunks.append('\\newcommand{\\'+name+'}{%\n'+'\n'.join(rows)+'\n}\n')
    rows=[]
    for a in architecture:
        c='/'.join(map(str,a['channels']));p=a['parts']
        rows.append(f"{a['head'].title()} & {a['width']:g} & {c} & {p['refine']:,} & {a['parameters']:,}"+r' \\')
    macro('MethodVariantRows',rows)
    rows=[];size=112
    for index,a in enumerate(conf,1):
        size=(size+a.stride-1)//a.stride
        rows.append(f"IR{index} & {a.input_channels} & {a.kernel} & {a.expanded_channels} & {a.out_channels} & {a.stride} & "+('Yes' if a.use_se else 'No')+' & '+('HS' if a.use_hs else 'RE')+f' & {size}'+r' \\')
    macro('MethodQcRows',rows)
    rows=[];core_minutes=0;configs=['base','abl_loss_l1','abl_no_distill','abl_crop128','abl_no_aug']
    run_paths=[]
    for config,label in zip(configs,['Baseline','L1 recipe','No KD losses','128-pixel crops','No augmentation']):
        metrics=[]
        for seed in range(3):
            p=Path(f'results/runs/{config}_s{seed}/metrics.json');run_paths.extend([p,p.with_name('config.yaml')])
            d=json.loads(p.read_text());metrics.append(d);core_minutes+=d['train_minutes']
        vals=[m['val_psnr'] for m in metrics]
        rows.append(label+' & '+' & '.join(f'{v:.3f}' for v in vals)+f' & {np.mean(vals):.3f} $\\pm$ {np.std(vals,ddof=1):.3f}'+r' \\')
    macro('MethodSeedRows',rows)
    rows=[]
    for family,label in [('qc_ce','Weighted CE'),('qc_focal','Focal')]:
        data=[]
        for seed in range(3):
            p=Path(f'results/runs/{family}_s{seed}/metrics.json');run_paths.extend([p,p.with_name('config.yaml')]);d=json.loads(p.read_text());data.append(d);core_minutes+=d['train_minutes']
        f=np.array([d['val_macro_f1'] for d in data]);r=np.array([d['val_high_cost_recall'] for d in data])
        rows.append(label+' & '+' & '.join(f'{v:.4f}' for v in f)+f' & {f.mean():.4f} $\\pm$ {f.std(ddof=1):.4f} & {r.mean():.4f} $\\pm$ {r.std(ddof=1):.4f}'+r' \\')
    macro('MethodQcSeedRows',rows)
    rows=[]
    eff=json.loads(Path('results/efficiency.json').read_text())['models']
    names=['student w1.0','student w0.75','student w0.5','slim w1.0','slim w0.75','slim w0.5']
    for run,name in zip(['final_s0','final_w075_s0','final_w05_s0','final_slim_w10_s0','final_slim_w075_s0','final_slim_w05_s0'],names):
        p=Path(f'results/runs/{run}/metrics.json');run_paths.extend([p,p.with_name('config.yaml')]);d=json.loads(p.read_text());core_minutes+=d['train_minutes']
        e=eff[name];rows.append(r'\file{'+run+'} & '+f"{e['params_M']:.3f} & {e['val_fp16']['psnr']:.3f} & {e['latency']['1280x720_fp16']['median_ms']:.2f} & {d['train_minutes']:.2f}"+r' \\')
    macro('MethodFinalRows',rows)
    chunks.append(f'\\newcommand{{\\MethodCoreMinutes}}{{{core_minutes:.2f}}}\n')
    assert abs(core_minutes-120.31987477540968)<.01
    # Verify conceptual one-factor recipes against the saved resolved configs.
    def flat_dict(obj,prefix=''):
        result={}
        for key,value in obj.items():
            if key in ['name','seed'] and not prefix:continue
            if isinstance(value,dict):result.update(flat_dict(value,prefix+key+'.'))
            else:result[prefix+key]=value
        return result
    # Every repeated run must use its named seed and the same resolved recipe.
    for family in configs+['qc_ce','qc_focal']:
        reference=None
        for seed in range(3):
            cfg=yaml.safe_load(Path(f'results/runs/{family}_s{seed}/config.yaml').read_text())
            assert cfg['seed']==seed and cfg['train']['iters']==1500
            resolved=flat_dict(cfg)
            assert reference is None or resolved==reference,(family,seed,'recipe drift')
            reference=resolved
    base=flat_dict(yaml.safe_load(Path('results/runs/base_s0/config.yaml').read_text()))
    expected={'abl_loss_l1':{'loss.recon','loss.census'},'abl_no_distill':{'loss.distill','loss.distill_flow'},
              'abl_crop128':{'data.crop'},'abl_no_aug':{'data.augment'}}
    differences={}
    for recipe,keys in expected.items():
        cfg=flat_dict(yaml.safe_load(Path(f'results/runs/{recipe}_s0/config.yaml').read_text()))
        changed={k for k in base.keys()|cfg.keys() if base.get(k)!=cfg.get(k)}
        assert changed==keys,(recipe,changed)
        differences[recipe]={k:[base.get(k),cfg.get(k)] for k in sorted(changed)}
    audit['resolved_ablation_changes']=differences;audit['core_training_minutes']=core_minutes
    (OUT/'architecture_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'tables.tex').write_text('% Code-derived dimensions and raw per-run records. SD: ddof=1.\n'+'\n'.join(chunks))
    sources=list(dict.fromkeys(run_paths+[Path(p) for p in ['scripts/build_methodology_report.py','docs/methodology_report.tex',
        'src/models/student.py','src/models/teacher.py','src/models/warp.py','src/models/frame_qc.py','src/losses.py',
        'src/train_vfi.py','src/train_qc.py','src/qc_data.py','src/qc_eval.py','src/adaptive.py','src/pipeline.py',
        'src/course_experiment.py','src/repair_experiment.py','src/uncertainty_eval.py','src/analysis_common.py',
        'src/explain_pair.py','src/attribution.py','src/metrics.py','src/utils.py','scripts/run_all.py',
        'scripts/prepare_vimeo.py','scripts/efficiency.py','scripts/prune_finetune.py','scripts/visualize_new_run.py',
        'results/efficiency.json','results/prune_finetune.json','results/qc/calibration.json','results/qc/qc_results_final.json',
        'results/uncertainty_tau.json','configs/adaptive_cpu_validated.json','results/course_cpu/vimeo_test_frozen/manifest.json',
        'results/course_cpu/vimeo_test_frozen/test_inputs.json','results/course_cpu/vimeo_test_frozen/test_analysis.json',
        'results/course_cpu/class_evidence_confirmation.json','results/report_figures/vimeo_test_complete/repair_pooled_counts.csv']]))
    (OUT/'source_manifest.json').write_text(json.dumps({'sources':{str(p):digest(p) for p in sources},
        'scope':'new methodology companion only; no training, Git or dataset evaluation'},indent=2)+'\n')
    build=Path(tempfile.mkdtemp(prefix='dnn-methodology.'))
    for i in range(3):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error',
                               '-output-directory='+str(build),'docs/methodology_report.tex'],capture_output=True,text=True)
        (build/f'pass-{i+1}.txt').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stdout[-5000:]+f'\nBuild logs: {build}')
    shutil.copyfile(build/'methodology_report.pdf',ROOT/'docs/methodology_report.pdf')
    shutil.copyfile(build/'methodology_report.log',OUT/'build.log')
    assert all(digest(ROOT/p)==h for p,h in protected.items()),'Existing IEEE report changed'
    print('Methodology PDF:',ROOT/'docs/methodology_report.pdf')
    print('Core training:',core_minutes,'minutes; 27 runs plus two magnitude fine-tunes.')
    print('Existing 12-page IEEE report unchanged. Logs:',build)

if __name__=='__main__':main()
