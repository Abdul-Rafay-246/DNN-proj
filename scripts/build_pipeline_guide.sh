#!/usr/bin/env bash
# Run from anywhere; all figure paths in the source are relative to the repo.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="$(mktemp -d /tmp/dnn-pipeline-guide.XXXXXX)"
cd "$repo_dir"
for pass in 1 2 3; do
  if ! pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
    -output-directory="$build_dir" docs/pipeline_guide.tex > "$build_dir/pass-$pass.txt" 2>&1; then
    cat "$build_dir/pass-$pass.txt"
    printf 'Build logs retained in %s\n' "$build_dir" >&2
    exit 1
  fi
done
cp "$build_dir/pipeline_guide.pdf" docs/pipeline_guide.pdf
printf 'PDF: %s/docs/pipeline_guide.pdf\nBuild logs: %s\n' "$repo_dir" "$build_dir"
