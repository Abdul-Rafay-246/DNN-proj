from pathlib import Path
from datetime import datetime
import hashlib
import json
import numpy as np
import pandas as pd

root=Path('/media/sel68/New_Volume/GitHub/DNN-proj')
run=root/'results/course_cpu/vimeo_test_frozen'
figures=root/'results/report_figures/vimeo_test_complete'
meta=json.loads((run/'manifest.json').read_text())
assert meta['status']=='complete' and meta['phase']=='final'
assert meta['arguments']['split']=='vimeo_test' and meta['arguments']['final']
assert meta['arguments']['no_git'] and meta['git']=='not queried (--no-git)'
assert meta['arguments']['all_examples'] and meta['arguments']['seeds']==[0]
assert meta['arguments']['fast_quality'] and meta['arguments']['repeats']==3
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
frozen_path=root/'configs/adaptive_cpu_validated.json'
frozen=json.loads(frozen_path.read_text())
assert sha(frozen_path)==meta['policy_sha256']
assert sha(run/'experiment_source.py')==meta['experiment_code_sha256']
assert sha(run/'uncertainty_tau_snapshot.json')==meta['uncertainty_sha256']==frozen['uncertainty_sha256']
for name,expected in frozen['implementation_sha256'].items(): assert sha(root/name)==expected
for argument,key in [('vfi','student_sha256'),('slim','slim_sha256')]:
 assert sha(meta['arguments'][argument])==frozen[key]==meta[key]
assert sha(root/'results/uncertainty_tau.json')==frozen['uncertainty_sha256']
validation=root/frozen['validation_run']
assert sha(validation/'manifest.json')==frozen['validation_manifest_sha256']
assert sha(validation/'per_pair.csv')==frozen['validation_results_sha256']
df=pd.read_csv(run/'per_pair.csv')
methods=meta['arguments']['methods']; n=meta['cases']
assert n==3782 and len(df)==n*len(methods)==meta['measurements']
assert not df.duplicated(['case','method']).any()
assert (df.groupby('case').method.nunique()==len(methods)).all()
assert (df.groupby('method').size()==n).all()
assert np.isfinite(df[['psnr','ssim','mae']].to_numpy()).all()
assert (df.groupby('method').latency_ms.count()==100).all()
timings=pd.read_csv(run/'timings.csv')
assert len(timings)==100*len(methods)
assert timings.case.nunique()==100
assert (timings.groupby('case').method.nunique()==len(methods)).all()
for values in timings.timing_repeats_ms:
 assert len(json.loads(values))==3
stats=df.groupby('method')[['psnr','ssim','mae','latency_ms','neural_calls']].mean()
stored=pd.read_csv(run/'per_seed.csv').set_index('method')
assert np.allclose(stats.sort_index().to_numpy(),stored[stats.columns].sort_index().to_numpy())
full=df[df.method=='student'].set_index('case')
policy=df[df.method=='student_policy'].set_index('case').reindex(full.index)
adaptive=df[df.method=='adaptive'].set_index('case').reindex(full.index)
seconds=(datetime.fromisoformat(meta['finished'])-datetime.fromisoformat(meta['started'])).total_seconds()
routes=adaptive.route.value_counts().to_dict()
decisions=policy.decision.value_counts().to_dict()
policy_delta=policy.psnr-full.psnr
rejected=policy.decision=='reject'
adaptive_delta=adaptive.psnr-policy.psnr
input_audit=json.loads((run/'test_inputs.json').read_text())
figmeta=json.loads((figures/'figure_manifest.json').read_text())
assert len(figmeta['figures'])==26
for item in figmeta['figures']:
 for ext in ['png','pdf']:
  assert (figures/(item['name']+'.'+ext)).stat().st_size>1000
for item in figmeta['sources']:
 assert sha(item['path'])==item['sha256']
paired=pd.read_csv(figures/'routing_paired_psnr_summary.csv')
bootstrap=pd.read_csv(figures/'routing_source_group_bootstrap.csv')
results={'scope':'frozen-policy official Vimeo test follow-up; midpoint reconstruction only',
         'quality_triplets':n,'methods':methods,'quality_records':len(df),'timed_pairs_per_method':100,
         'timing_repeats':3,'elapsed_seconds':seconds,'quality_seconds':meta['quality_seconds'],
         'timing_seconds':meta['timing_seconds'],'means':stats.to_dict(orient='index'),
         'adaptive_routes':routes,'existing_policy_decisions':decisions,
         'adaptive_vs_existing_psnr_delta_db':float(adaptive_delta.mean()),
         'adaptive_changed_outputs_vs_existing':int((adaptive.prediction_sha256!=policy.prediction_sha256).sum()),
         'adaptive_neural_calls_avoided':int(n-adaptive.neural_calls.sum()),
         'adaptive_latency_change_percent':float((stats.loc['adaptive','latency_ms']/stats.loc['student_policy','latency_ms']-1)*100),
         'slim_latency_reduction_percent_vs_raw_full':float((1-stats.loc['slim','latency_ms']/stats.loc['student','latency_ms'])*100),
         'slim_psnr_delta_db_vs_raw_full':float(stats.loc['slim','psnr']-stats.loc['student','psnr']),
         'farneback_latency_reduction_percent_vs_raw_full':float((1-stats.loc['farneback','latency_ms']/stats.loc['student','latency_ms'])*100),
         'farneback_psnr_delta_db_vs_raw_full':float(stats.loc['farneback','psnr']-stats.loc['student','psnr']),
         'existing_policy_vs_raw_full_psnr_delta_db':float(policy_delta.mean()),
         'rejected_pairs':int(rejected.sum()),'rejected_pairs_improved_vs_raw':int((policy_delta[rejected]>1e-6).sum()),
         'rejected_pairs_worsened_vs_raw':int((policy_delta[rejected]<-1e-6).sum()),
         'rejected_mean_psnr_delta_vs_raw':float(policy_delta[rejected].mean()) if rejected.any() else None,
         'predicted_scale_vs_mae_pearson':float(full.u.corr(full.mae)),
         'predicted_scale_vs_mae_spearman':float(full.u.rank().corr(full.mae.rank())),
         'input_audit':input_audit,'figure_pairs':len(figmeta['figures']),
         'paired_comparisons':paired.drop(columns=['Unnamed: 0'],errors='ignore').to_dict(orient='records'),
         'group_bootstrap':bootstrap.drop(columns=['Unnamed: 0'],errors='ignore').to_dict(orient='records')}
global_only=df[df.method=='global_only'].set_index('case').reindex(full.index)
changed=global_only.prediction_sha256!=adaptive.prediction_sha256
results['global_only_changes_vs_adaptive']=[{'case':case,'global_only_psnr':float(global_only.loc[case,'psnr']), 'adaptive_psnr':float(adaptive.loc[case,'psnr']), 'global_change':float(global_only.loc[case,'global_change']), 'max_tile_change':float(global_only.loc[case,'max_tile_change'])} for case in changed[changed].index]
(run/'test_analysis.json').write_text(json.dumps(results,indent=2)+'\n')
labels={'duplicate':'Duplicate endpoint','average':'Endpoint average','farneback':'Farneback optical flow',
        'student':'Full student (raw)','slim':'Slim student (raw)','student_policy':'Existing uncertainty policy',
        'adaptive':'Frozen adaptive policy','no_static':'Without static shortcut','global_only':'Global-only static check',
        'no_cut':'Without cut guard','no_uncertainty':'Without uncertainty rejection'}
lines=['# Final frozen-policy test comparison','',
       f'Completed on the i3-1315U CPU, four PyTorch threads, FP32, native 448×256. Experiment elapsed time: **{seconds/60:.2f} minutes** ({seconds:.1f} seconds). Model initialization precedes the manifest timer.',
       '', '## What was evaluated','',
       f'All **{n:,} official Vimeo test triplets** on the same 11 approaches: **{len(df):,} quality records**. Each triplet has two endpoint inputs and a real middle-frame target. Models, routing thresholds and saved uncertainty calibration were frozen after validation; none was selected or retrained on test results.',
       '',
       'Quality scores use every triplet. Latency is measured independently on a fixed common sample of 100 triplets, three repeats and two warmups per method/resolution. Each table latency averages the pair medians. Timed outputs were checked against quality-pass output hashes. Prediction reuse between policy variants speeds the quality pass but is excluded from latency measurements.',
       '',
       '**This is midpoint reconstruction, not upscaling, blur removal or a new test of QC-requested source repairs.** The two trained networks are the full and slim students. Duplicate/average/Farneback are baselines; policy variants share the full student weights. The teacher was not loaded in this CPU run.',
       '', '## Main results','',
       '| Approach | Mean PSNR (dB, higher better) | SSIM (higher better) | CPU midpoint latency (ms, lower better) | Calls/pair |',
       '|---|---:|---:|---:|---:|']
for name in methods:
 r=stats.loc[name]
 lines.append(f'| {labels[name]} | {r.psnr:.4f} | {r.ssim:.5f} | {r.latency_ms:.2f} | {r.neural_calls:.4f} |')
lines += ['', '## What the results mean','',
 f'The full student reconstructs the true midpoint at {stats.loc["student","psnr"]:.4f} dB / {stats.loc["student","ssim"]:.5f} SSIM. Its gains over duplication, simple averaging and classical optical flow can be read directly from the same-case table. Paired scatter plots show exceptions rather than assuming every neural prediction wins.',
 '',
 f'The slim student changes PSNR by {results["slim_psnr_delta_db_vs_raw_full"]:+.4f} dB versus the raw full student and reduces measured midpoint latency by {results["slim_latency_reduction_percent_vs_raw_full"]:.1f}%. This is a measured quality/cost trade-off, not a quality improvement.',
 '',
 f'Farneback changes PSNR by {results["farneback_psnr_delta_db_vs_raw_full"]:+.4f} dB versus the raw full student and reduces latency by {results["farneback_latency_reduction_percent_vs_raw_full"]:.1f}%. It requires no learned interpolation weights or training.',
 '',
 f'The adaptive candidate changes mean PSNR by {results["adaptive_vs_existing_psnr_delta_db"]:+.4f} dB versus the existing policy, changes {results["adaptive_changed_outputs_vs_existing"]} emitted outputs, skips {results["adaptive_neural_calls_avoided"]}/{n} neural calls, and changes measured latency by {results["adaptive_latency_change_percent"]:+.1f}%. Routes: {routes}. A positive latency change is overhead. These measurements decide whether a natural-test speed benefit was demonstrated; synthetic still/cut savings alone do not establish that benefit.',
 '',
 f'The original uncertainty policy rejects {int(rejected.sum())} triplets and emits a duplicate endpoint for them. Its mean PSNR difference from raw full-student predictions is {policy_delta.mean():+.4f} dB. Among the rejected cases, {results["rejected_pairs_improved_vs_raw"]} improve and {results["rejected_pairs_worsened_vs_raw"]} worsen versus emitting the raw prediction. Decision counts: {decisions}. Flagged predictions are still emitted; a flag requests review.',
 '',
 f'Predicted scale and observed raw MAE have Pearson correlation {results["predicted_scale_vs_mae_pearson"]:.3f} and rank correlation {results["predicted_scale_vs_mae_spearman"]:.3f}. Association with difficulty does not prove that duplicate rejection improves reconstruction, that uncertainty is calibrated under shift, or that source repair is safe. The uncertainty/error and frozen-rejection figures make these different questions visible.',
 '', f"The global-only static-check ablation changes {int(changed.sum())} outputs versus the spatially guarded adaptive policy. Per-case quality and signal differences are recorded in test_analysis.json. A small global average can conceal localized motion; this ablation is descriptive evidence, not a claim of an overall adaptive speedup.", '', '## Pairing and source-group intervals','',
 'The group-bootstrap table uses 2,000 resamples of the 78 source-video groups, preserving all evaluated triplets within sampled groups. Intervals describe test-group sampling variation for these frozen weights. They are not new training seeds, learned confidence guarantees or proof of new-domain generalization. The source-group scores and per-case paired gains are exported as CSV.',
 '', '| Candidate minus reference | Mean PSNR gain (dB) | 95% group-bootstrap interval |', '|---|---:|---|']
for _,row in bootstrap.iterrows():
 lines.append(f'| {labels[row.candidate]} minus {labels[row.reference]} | {row.mean_delta_db:+.4f} | [{row.lower_95:+.4f}, {row.upper_95:+.4f}] |')
lines += ['', '## Figures to use in the report','',
 'All figure files are in `results/report_figures/vimeo_test_complete/`, with PNG, PDF, CSV source tables, `CAPTIONS.md` and `figure_manifest.json`.',
 '',
 '- `routing_quality_latency.pdf` and `routing_pareto.pdf`: quality versus measured CPU cost.',
 '- `routing_example_distributions.pdf`, `routing_paired_quality.pdf`: individual-case variation and baseline comparisons.',
 '- `routing_source_group_bootstrap.pdf`: paired mean differences with group-sampling intervals.',
 '- `routing_uncertainty_error.pdf`, `routing_frozen_rejection_impact.pdf`: risk/error association and the actual effect of frozen rejection.',
 '- `routing_routes.pdf`, `routing_decisions.pdf`, condition heatmaps: behavior of the routing gates and decisions.',
 '- `training_ablations.pdf`, `training_validation_progress.pdf`: the previously saved independent training-seed study.',
 '- `repair_preservation_tradeoff.pdf`, `repair_quality_review_runtime.pdf`: the previously saved synthetic repair confirmation, separate from this natural midpoint test.',
 '- `natural_baselines.pdf`, `qc_confusion.pdf`, `qc_shift_calibration.pdf`, `model_efficiency.pdf`: explicitly archived teacher/student reference, QC and GPU evidence. They were not rerun on CPU here.',
 '',
 'There are **26 PNG/PDF figure pairs**: 13 analyze the fresh midpoint test, five show fixed-index qualitative baseline comparisons, and eight show explicitly selected historical/context evidence. The five fixed qualitative indices are declared in `qualitative_plan.json`, and display predictions were regenerated and checked against saved quality scores; byte-hash matches and small cross-process FP32 differences are logged in `qualitative_checks.json`. The original evaluator and its same-process uncached timing outputs matched exactly. Their short additional forward passes are excluded from measured latency. Five worst adaptive-output panels are also saved in the test run\'s `failures/` directory. Dense scatter points are rasterized within PDF figures; axes and labels remain vector graphics.',
 '', '## Five lowest-scoring adaptive examples','',
 '| Case | Adaptive PSNR | Raw full PSNR | Farneback PSNR | Route / decision |', '|---|---:|---:|---:|---|']
for item in meta['failure_cases']:
 case=item['case']; rows=df[df.case==case].set_index('method')
 lines.append(f'| {case} | {rows.loc["adaptive","psnr"]:.2f} | {rows.loc["student","psnr"]:.2f} | {rows.loc["farneback","psnr"]:.2f} | {item["route"]} / {item["decision"]} |')
lines += ['', 'These examples were selected after scoring as the five lowest adaptive PSNR cases. They are failure diagnostics, not a random visual sample. Scene-specific causes require inspecting the panels and underlying footage; a score difference alone does not establish a semantic cause.',
 '', '## Evidence limits and report claims','',
 '- The official Vimeo test cache has 78 source groups. Test and validation have zero identical triplet IDs, but all four validation groups also appear in test. Test IDs are disjoint from the saved 15,000-ID training pool; 73 inferred training source groups also appear in test. This is the conventional in-distribution split, not a new source-disjoint or shifted-video benchmark.',
 '- The original benchmark results were already known. This is a frozen-policy follow-up comparison, not a newly blind test of the entire project. No settings were changed after test access.',
 '- Quality is scored on quantized RGB outputs, including actual duplicate fallbacks. GPU FP16 historical scores need not match CPU FP32 scores exactly.',
 '- Timing excludes model load, video decode/encode, QC classification, source repair and metric computation. Do not convert this table directly into an end-to-end video FPS claim.',
 '- No fresh training, QC test, natural defect-annotation test, two-frame-gap repair calibration, LPIPS pass or teacher inference was performed. LPIPS/teacher/QC figures supplied in the context section are archived measurements.',
 '- Preserve negative findings. A safe mean-quality budget or a good uncertainty/error correlation does not by itself demonstrate a CPU-saving or repair-quality improvement.',
 '', '## Reproducibility checks','',
 'Verified matched case counts, all 11 methods, 100 timed pairs per method, three repeats, finite quality metrics, source hashes, frozen model/config/calibration identity, source-group ID hashes, figure-source checksums and complete figure files. No Git commands were run. Existing validation results and the original final-evaluation marker remain intact.',
 '', 'Machine-readable results: `test_analysis.json`; raw scores: `per_pair.csv`; uncached timings: `timings.csv`; execution/config/data provenance: `manifest.json`, `experiment_source.py`, `uncertainty_tau_snapshot.json`, `test_inputs.json`.']
(run/'TEST_RESULTS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:v for k,v in results.items() if k not in ['input_audit','paired_comparisons','group_bootstrap','means']},indent=2))
print(stats.to_string())
