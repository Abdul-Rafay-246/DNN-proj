# Architecture diagrams

These diagrams describe the current implementation rather than a proposed future model.

| Diagram | Explanation |
|---|---|
| [System overview](system_overview.svg) | Two-pass QC/source repair followed by midpoint insertion and logging. |
| [Student architecture](student_architecture.svg) | Shared features, three flow stages, backward warps, blend, RGB/error-scale head. |
| [One IFBlock](ifblock.svg) | Channel counts, residual units, resizing, and output split. |
| [Training supervision](training_supervision.svg) | Teacher inheritance, image/flow distillation, ground truth, and scale loss. |
| [QC architecture](qc_architecture.svg) | Six-channel input and complete backbone-to-confidence path. |
| [Midpoint routing](midpoint_routing.svg) | Observable gates followed by learned risk decisions. |
| [Source repair](source_repair.svg) | Eligibility, candidate generation, risk/evidence guards, and preservation. |
| [Experiment design](experiment_design.svg) | Data roles, trained comparisons, validation freeze, and separate test scopes. |

Every diagram has an editable `.dot` source, a vector `.svg`, and a `.png` alternative with the same basename. Blue boxes are learned processing, orange boxes are rules/losses, green boxes are outputs, and grey boxes are data/context. Dashed arrows mark training supervision or initialization where labeled; they do not imply a deployment connection.

Regenerate with Graphviz installed:

```bash
python3 Reading/assets/build_diagrams.py
```

The builder only reads the DOT sources and writes these diagram SVG/PNG files. It does not import the ML project, load data, run inference, invoke Git, or contact a service. Graphviz `dot` is a rendering dependency for regeneration, not for reading the exported images. Each file can also be rendered directly with `dot -Tsvg input.dot -o output.svg`.

Existing experimental charts remain linked from their original `results/` or `docs/report_assets/` paths. The architecture diagrams are explanatory drawings, not measured result figures.

## Reading PDFs

To regenerate the individual guide PDFs, reading-index PDF, and complete book:

```bash
python3 -B Reading/assets/build_reading_pdfs.py
```

This requires `markdown-it-py`, pdfLaTeX, Graphviz, `pdfinfo`, and `pdftotext`. Outputs go to `Reading/PDFs/`, with a build manifest containing page counts, source hashes, image/table counts, and layout-check results. Intermediate LaTeX and logs remain in the temporary build directory recorded in that manifest. Code blocks transliterate mathematical symbols to readable ASCII; prose retains the mathematical notation. Nothing is trained or evaluated.
