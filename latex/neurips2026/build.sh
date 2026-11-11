#!/usr/bin/env bash
# Build the paper (main.tex) and the poster (poster.tex) into build/.
set -euo pipefail

latex_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$latex_dir/../.." && pwd)"
python="${BOFUS_PYTHON:-$repo_dir/.venv/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/bofus-matplotlib}"
mkdir -p "$MPLCONFIGDIR"

if command -v latexmk >/dev/null 2>&1; then
  latexmk_cmd="$(command -v latexmk)"
elif [[ -x "${HOME:-}/.local/bin/latexmk" ]]; then
  latexmk_cmd="${HOME}/.local/bin/latexmk"
else
  echo "latexmk is required to build the paper and poster" >&2
  exit 1
fi

cd "$latex_dir"
"$latexmk_cmd" main.tex

# poster result panels come straight from the saved results
"$python" figures/make_result_figs.py \
  "$repo_dir/papers/neurips2026/results/ys_filtered.parquet" \
  figures figures/solutions.json
"$python" figures/make_strata_fig.py figures/strata_3d.png
"$python" figures/mask_mosaic_labels.py figures/vlse_mosaic.png figures/vlse_mosaic_maroon.png
"$latexmk_cmd" -xelatex poster.tex
