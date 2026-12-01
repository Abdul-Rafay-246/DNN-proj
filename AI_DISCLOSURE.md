# AI use disclosure

The team used an AI coding assistant (Claude Code, Anthropic) while building this project. It was used for:

- setting up the environment and checking it (GPU/CUDA test, `env_report.md`);
- writing the project skeleton, boilerplate and helper code (seeding, logging, checkpointing, configs);
- drafting model, training, evaluation and demo code, under the team's direction and following the team's project plan;
- drafting documentation (README, these notes) for the team to edit.

The project idea, the experimental design (ablations, locked shifted test set, decision rules) and the targets were
specified by the team. The team reviewed, ran and is responsible for all code and all reported results. Every number
in `RESULTS.md` is produced by a script in this repository from saved results files.

This list is updated as the project goes on:
| Date | What the assistant did |
|---|---|
| 2026-12-01 | Environment setup and check, project skeleton, utils, base config, docs |
| 2026-12-01 | Data download/locking scripts, motion analysis, skip-frame set, teacher wrapper, student model, losses, training loop, ablation configs |
