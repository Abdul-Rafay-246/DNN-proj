# Understanding the complete video-frame project

This is a guided explanation of the implementation and the experiments already recorded in this repository. It assumes you understand neural networks, CNNs, backpropagation, and ordinary training/validation/test splits. It introduces the other ideas when they first become useful, including encoders, optical flow, warping, distillation, pruning, calibration, and attribution.

**The project question:** When should a limited-compute video system spend a neural inference, change an original frame, or ask a person to review it?

There are three audiences: the editor wants valid source frames preserved; the reviewer wants defects caught and useful confidence; the operator wants affordable processing time and memory. An improvement for one audience can make another outcome worse. The experiments measure those tradeoffs separately.

## PDF editions

Read the [complete PDF book](PDFs/Complete_Reading_Guide.pdf), or choose an individual guide from [PDFs/](PDFs/). The folder contains all 12 guide PDFs and a [reading-index PDF](PDFs/00_reading_index.pdf). Diagrams, tables, mathematical notation, and code examples are included. The combined book links between guides internally; individual guides link to their PDF siblings.

## Read in this order

| Guide | What it explains |
|---|---|
| [1. Problem and complete system](01_problem_and_system.md) | The task, terminology, proposed contributions, and the path from video to output. |
| [2. Data and experimental design](02_data_and_experiment_design.md) | Triplets, validation caches, exact split sizes, synthetic labels, and leakage limits. |
| [3. Interpolator architecture](03_interpolator_architecture.md) | Encoders, intermediate flow, every student stage, tensor shapes, blending, and refinement heads. |
| [4. Learning and compression](04_learning_and_compression.md) | Teacher initialization, structured pruning, losses, optimizer settings, and training budgets. |
| [5. Temporal quality classifier](05_temporal_quality_classifier.md) | Six-channel input, full MobileNetV3-Small structure, defect generation, CE/focal, and confidence calibration. |
| [6. Routing, repair, and video execution](06_routing_repair_and_video_execution.md) | Exact thresholds, decision order, repair guards, CSV semantics, memory, and output timing. |
| [7. Baselines, ablations, and seeds](07_baselines_ablations_and_seeds.md) | Every comparison, the factor it changes, all run families, and what each seed means. |
| [8. Metrics, evaluation, and findings](08_metrics_evaluation_and_findings.md) | Fair timing, PSNR/SSIM/LPIPS, calibration, statistical intervals, and measured results. |
| [9. Explainability and failure analysis](09_explainability_and_failure_analysis.md) | Flow and mask views, uncertainty, Grad-CAM, masking controls, failures, and improvement proposals. |
| [10. Setup and reproduction](10_setup_and_reproduction.md) | Files needed, CPU versus GPU work, runnable commands, output locations, and troubleshooting. |
| [11. Glossary and evidence index](11_glossary_and_evidence_index.md) | Definitions, a parameter lookup table, primary references, and source-to-claim mappings. |
| [12. Supporting diagnostics and original workflow](12_supporting_diagnostics_and_archived_workflow.md) | RAFT motion analysis, stress-test strengths, unusual-input probes, masked fine-tuning, and dataset locks. |

Each guide starts with the idea and then specifies the actual implementation. Tables contain the values used here; a worked example connects the notation to pixels or video frames. Linked code and saved files let you verify the details without having to infer them from prose.

## Architecture at a glance

![Complete system: source-frame inspection and repair followed by midpoint generation](assets/system_overview.svg)

The two passes are sequential. QC can request a replacement at an **existing input time**; the interpolator also creates images at **new midpoint times**. Those are different uses of the same interpolation network, with different evaluation evidence.

## What is established, and what remains a proposal?

- **Established by training records:** 15 interpolation ablation runs, six final width/head variants, six QC loss-study runs, and two additional masked-pruning fine-tunes.
- **Established by the CPU follow-up:** all 3,782 official Vimeo test triplets evaluated with 11 approaches, using frozen full/slim weights. The teacher and QC tests were not rerun in that follow-up.
- **Established on small synthetic repair fixtures:** guards reduce harmful edits to valid frames, with a reduction in successful defect correction.
- **Implemented but not demonstrated as a natural-video speed improvement:** adaptive midpoint routing. It saves zero neural calls on the natural test set and adds overhead.
- **Proposals only:** real-codec training improvements, a locally aggregated risk score, revised fallback selection, restoring an intermediate flow stage, quantization, and streaming video execution. Their expected effects are hypotheses.

## How to use these documents

For a presentation, read Guides 1, 3, 6, 7, and 8 first. For implementation work, read all guides and follow the code links. For report writing, use the measured results and their stated scopes in Guide 8; link to the existing figures rather than treating every image as a fresh experiment.

The diagrams are ordinary vector SVGs, with PNG alternatives and editable Graphviz sources in [assets/](assets/README.md). They do not require Mermaid or an external service to display. Existing report figures are embedded by relative links and remain in their original locations.

This reading set was written on **5 December 2026**, using the current code, resolved configurations, and saved results. Creating it did not train models or rerun dataset evaluation. [source_manifest.json](source_manifest.json) records the source-file checksums used for this documentation snapshot. The existing [IEEE report](../docs/ieee_report.pdf), [methodology report](../docs/methodology_report.pdf), and [run guide](../NEW_RUN.md) remain separate companions.
