#!/usr/bin/env bash
# Clone the tested AReaL revision and apply this repository's SAO integration.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AREAL_REPO="${AREAL_REPO:-https://github.com/inclusionAI/AReaL.git}"
AREAL_COMMIT="${AREAL_COMMIT:-3cf0dfbd2b0fbeabd6977184980e189d1567747a}"
AREAL_ROOT="${AREAL_ROOT:-$ROOT/vendor/AReaL}"
PATCHES=(
  "$ROOT/patches/areal-sao.patch"
  "$ROOT/patches/areal-ri-tbrm-fixes.patch"
  "$ROOT/patches/areal-sao-token.patch"
  "$ROOT/patches/areal-sao-token-clipped-u.patch"
)
INSTALL="${INSTALL:-0}"
INFERENCE_BACKEND="${INFERENCE_BACKEND:-vllm}"

for PATCH in "${PATCHES[@]}"; do
  if [[ ! -f "$PATCH" ]]; then
    echo "missing patch: $PATCH" >&2
    exit 1
  fi
done

if [[ ! -d "$AREAL_ROOT/.git" ]]; then
  mkdir -p "$(dirname "$AREAL_ROOT")"
  git clone "$AREAL_REPO" "$AREAL_ROOT"
fi

git -C "$AREAL_ROOT" fetch origin "$AREAL_COMMIT"
git -C "$AREAL_ROOT" checkout --detach "$AREAL_COMMIT"

apply_patch() {
  local patch="$1"
  if git -C "$AREAL_ROOT" apply --check "$patch"; then
    git -C "$AREAL_ROOT" apply "$patch"
    echo "applied patch: $patch"
  else
    echo "patch does not apply cleanly to AReaL $AREAL_COMMIT: $patch" >&2
    exit 1
  fi
}

# The second patch modifies files that the first one also touches, so a plain
# reverse-check cannot tell whether the stack is already applied.  Use stable
# markers from each patch instead.
if grep -q "prepare_ri_tbrm_batch" "$AREAL_ROOT/areal/trainer/ppo/actor.py"; then
  echo "base SAO/RI-TBRM patch already applied: ${PATCHES[0]}"
elif grep -q "RI-TBRM enabled" "$AREAL_ROOT/areal/trainer/ppo/actor.py"; then
  echo "Existing AReaL checkout lacks suffix TBRM. Set AREAL_ROOT to a fresh directory." >&2
  exit 1
else
  apply_patch "${PATCHES[0]}"
fi
if grep -q "Let transformers' mask factory" "$AREAL_ROOT/areal/engine/fsdp_engine.py"; then
  echo "packed-attention/logprob fix already applied: ${PATCHES[1]}"
else
  apply_patch "${PATCHES[1]}"
fi
if git -C "$AREAL_ROOT" apply --reverse --check "${PATCHES[2]}" >/dev/null 2>&1; then
  echo "SAO token patch already applied: ${PATCHES[2]}"
elif grep -q "sao_token_advantages" "$AREAL_ROOT/areal/trainer/ppo/actor.py"; then
  echo "This AReaL checkout uses the online SAO critic. Set AREAL_ROOT to a fresh directory for frozen SAO." >&2
  exit 1
else
  apply_patch "${PATCHES[2]}"
fi
if grep -q "prepare_sao_token_clipped_value_batch" "$AREAL_ROOT/areal/trainer/ppo/actor.py"; then
  echo "SAO token clipped-U patch already applied: ${PATCHES[3]}"
else
  apply_patch "${PATCHES[3]}"
fi

if [[ "$INSTALL" == "1" ]]; then
  command -v uv >/dev/null 2>&1 || python3 -m pip install uv
  cd "$AREAL_ROOT"
  if [[ "$INFERENCE_BACKEND" == "vllm" ]]; then
    cp pyproject.vllm.toml pyproject.toml
    cp uv.vllm.lock uv.lock
  elif [[ "$INFERENCE_BACKEND" != "sglang" ]]; then
    echo "INFERENCE_BACKEND must be vllm or sglang" >&2
    exit 2
  fi
  uv sync --extra cuda
fi

cat <<EOF
AReaL ready at: $AREAL_ROOT
Revision: $AREAL_COMMIT
INSTALL=$INSTALL (1 = uv sync cuda env under $AREAL_ROOT/.venv)

Next:
  export AREAL_ROOT="$AREAL_ROOT"
  export PYTHONPATH="$AREAL_ROOT:$ROOT"
$([ "$INSTALL" = "1" ] || echo "  # for training: INSTALL=1 INFERENCE_BACKEND=vllm $0")
  # mirror override: AREAL_REPO=<git-url> $0
EOF
