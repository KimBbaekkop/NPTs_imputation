#!/usr/bin/env bash
# Fetch the original ReMasker code and apply the changes used in this study.
#
# The original repository (https://github.com/tydusky/remasker) has no license
# file, so its code is not copied into this repository. This script clones it
# into remasker/upstream (ignored by git) at the commit the study started from
# and applies two patches:
#   remasker.patch          changes used for the reported results: MAR/MNAR
#                           training masks, best-epoch selection on a fixed
#                           validation mask, NumPy 2 fix
#   remasker_imports.patch  removes unused imports (hyperimpute, tkinter,
#                           timm.optim) so that the code runs without them
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UPSTREAM="$HERE/upstream"
COMMIT=69b410819c0d096fab111bb8b0e54c1edd4efcc2

if [[ -d "$UPSTREAM" ]]; then
  echo "remasker/upstream already exists; delete it to set it up again." >&2
  exit 1
fi
git clone https://github.com/tydusky/remasker.git "$UPSTREAM"
git -C "$UPSTREAM" checkout -q "$COMMIT"
git -C "$UPSTREAM" apply "$HERE/remasker.patch"
git -C "$UPSTREAM" apply "$HERE/remasker_imports.patch"
echo "ReMasker set up in $UPSTREAM (commit ${COMMIT:0:7} + patches)."
