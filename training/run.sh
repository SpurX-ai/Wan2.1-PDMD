#!/usr/bin/env bash
# Bootstrap once per backend. All generated files stay outside the Git index.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
caller=$PWD
cd "$root"
case "${1:-}" in
  wan) upstream=ModelTC/LightX2V; revision=3c13435237034184dcf9875ba81bca90be2550ea; version=3.12 ;;
  *) echo 'Usage: ./run.sh wan [--smoke] [--prepare-only] [--help]'; exit 2 ;;
esac
backend=$1
shift
data_check=false
hub_data=false
for arg in "$@"; do
    case "$arg" in
        --data-check) data_check=true ;;
        --hf-dataset|--hf-dataset=*) hub_data=true ;;
    esac
done
if $data_check; then
    cd "$caller"
    if $hub_data; then
        exec uv run --no-project --with huggingface-hub "$root/run.py" "$backend" "$@"
    fi
    exec python3 "$root/run.py" "$backend" "$@"
fi
for arg in "$@"; do
  case "$arg" in --help|-h|--check) cd "$caller"; exec python3 "$root/run.py" "$backend" "$@" ;; esac
done
export PDMD_WORK="$(realpath -m "${PDMD_WORK:-.work}")"
repo="$PDMD_WORK/src/$backend"
envdir="$PDMD_WORK/env/$backend"
mkdir -p "$PDMD_WORK/src" "$PDMD_WORK/env"
exec 9>"$PDMD_WORK/$backend.setup.lock"
flock 9
if [[ ! -d "$repo/.git" ]]; then git init -q "$repo"; fi
if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C "$repo" fetch --depth=1 "https://github.com/$upstream.git" "$revision"
fi
git -C "$repo" checkout -q --detach "$revision"
export PYTHONPATH="$repo/lightx2v_train"
requirements="$root/../requirements/wan.txt"
common_requirements="$root/../requirements.txt"
fingerprint=$(cat run.sh "$common_requirements" "$requirements" | sha256sum | cut -d' ' -f1)
marker="$envdir/.ready-$revision-$fingerprint"
if [[ ! -e "$marker" ]]; then
  uv venv --allow-existing --python "$version" "$envdir"
  py="$envdir/bin/python"
  uv pip install --python "$py" -r "$common_requirements"
  uv pip install --python "$py" -r "$requirements"
  MAX_JOBS="${MAX_JOBS:-4}" uv pip install --python "$py" --no-build-isolation flash-attn==2.8.3
  "$py" -c 'import flash_attn; from lightx2v_train.trainers.dmd.trainer import DmdTrainer'
  touch "$marker"
fi
flock -u 9
exec 9>&-
cd "$caller"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
if [[ "${PDMD_ACTION:-train}" == infer ]]; then
    exec "$envdir/bin/python" "$root/../infer.py" "$PDMD_MODEL" "$@"
fi
exec "$envdir/bin/python" "$root/run.py" "$backend" "$@"
