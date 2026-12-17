#!/usr/bin/env bash
# Only --quickstart may fetch dependencies. The recall containers stay offline.
set -euo pipefail
if [[ $# != 1 || $1 == --help || ( $1 == -* && $1 != --quickstart ) ]]; then
  echo 'Usage: bash demo.sh --quickstart   # download, build and run on Linux AArch64'
  echo '       bash demo.sh HF_HOME        # offline run with preloaded images and models'
  [[ ${1:-} == --help && $# == 1 ]] && exit 0
  exit 2
fi
[[ $EUID != 0 && $(uname -m) == aarch64 ]] && grep -qw asimddp /proc/cpuinfo || {
  echo 'Requires non-root Linux AArch64 with ASIMDDP' >&2; exit 2;
}
mode=$1
api=${A1_DEMO_IMAGE:-localhost/hindsight-api:1.3.2-a1-opt228}
if [[ $mode == --quickstart ]]; then
  [[ $api =~ ^localhost/hindsight-api:[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$ ]] || {
    echo 'Quick start requires a local image name: localhost/hindsight-api:TAG' >&2; exit 2;
  }
  command -v hf >/dev/null || { echo 'Install the Hugging Face CLI (hf) first' >&2; exit 2; }
  cache=$(realpath -m -- "${HF_HOME:-$HOME/.cache/huggingface}")
else
  cache=$(realpath -- "$1")
fi
cd "$(dirname "$0")"
pg=docker.io/pgvector/pgvector@sha256:9bfe4cf3b6d4ee50bf19d3f4f76885f473eb1223e22d367ff110e99f5f90fc13
[[ $(podman info --format '{{.Host.Security.Rootless}}') == true ]]
if [[ $mode == --quickstart ]]; then
  if podman image exists "$api"; then
    echo 'Image already exists. If trusted, rerun offline with: bash demo.sh "${HF_HOME:-$HOME/.cache/huggingface}"' >&2
    exit 2
  else
    [[ $? == 1 ]] || exit 1
  fi
  podman pull "$(awk '/^FROM / {print $2}' baseline/Containerfile)"
  podman pull "$pg"
fi
umask 077
work=$(mktemp -d)
db=''
cleanup() {
  local status=$?
  trap - EXIT
  if [[ -n $db ]]; then podman rm -fv "$db" >/dev/null || status=1; fi
  podman unshare rm -rf -- "$work" || status=1
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
cp runtime/{backend,batching,candidate,demo,precision,review_control,service}.py "$work/"
gcc -O3 -mcpu=neoverse-n1 -Wall -Wextra -Werror -fPIC -shared runtime/dot.c -o "$work/dot.so" -lm
objdump -d "$work/dot.so" | awk '/[[:space:]]sdot[[:space:]]/ { n++ } END { if(!n)exit 1 }'

# Only dereference the pinned files, never mount a home directory or hub token.
snapshot() {
  local repo=$1 model=${1/\//--} revision=$2 digest=$3
  shift 3
  local src="$cache/hub/models--$model/snapshots/$revision" dst="$work/cache/hub/models--$model"
  local files=(config.json config_sentence_transformers.json sentence_bert_config.json tokenizer_config.json model.safetensors tokenizer.json "$@")
  mkdir -p "$dst/refs" "$dst/snapshots/$revision"
  printf %s "$revision" > "$dst/refs/main"
  if [[ $mode == --quickstart ]]; then
    hf download "$repo" "${files[@]}" --revision "$revision" --cache-dir "$cache/hub"
  fi
  podman unshare bash -ec 'cd "$1"; out=$2; shift 2; cp -L --parents -- "$@" "$out"' bash "$src" "$dst/snapshots/$revision" "${files[@]}"
  if [[ $(cd "$dst/snapshots/$revision" && podman unshare sha256sum "${files[@]}" | sha256sum | cut -d' ' -f1) != "$digest" ]]; then
    echo "Unexpected snapshot: $model" >&2; exit 1
  fi
}
snapshot hindsight-ai/hs-rerank-1 6bc7caf42bfcd5873ed76309cd0785cb1f550f51 fe4a6f40dd27357b478288c748da9ee35b21405351487701ede42fdf68ae56cd
snapshot sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 e8f8c211226b894fcb81acc59f3b34ba3efd5f42 66b57cfdc912adfef8dcb6e1c46754ed7ae170d959482ea0febb1d1db6c24a76 1_Pooling/config.json modules.json sentencepiece.bpe.model special_tokens_map.json unigram.json
if [[ $mode == --quickstart ]]; then
  A1_BUILD_IMAGE="$api" sh baseline/build.sh
fi
api=$(podman image inspect --format '{{.Id}}' "$api")
pg=$(podman image inspect --format '{{.Id}}' "$pg")
podman unshare chown -R 1000:1000 "$work"
common=(--pull=never --cap-drop=ALL --security-opt=no-new-privileges --log-driver=none --pids-limit=512)
db=$(podman run -d "${common[@]}" --network=none --timeout=600 --user 999:999 \
  --memory=1500m --memory-swap=1500m --tmpfs /var/lib/postgresql:rw,size=768m,mode=1777 \
  -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=demo "$pg" -c listen_addresses=127.0.0.1)
[[ $(podman inspect --format '{{.HostConfig.NetworkMode}}' "$db") == none ]]
timeout 30 podman exec "$db" sh -ec 'until pg_isready -q -h 127.0.0.1 -U postgres -d demo; do sleep .2; done'
podman run --rm "${common[@]}" --network="container:$db" --timeout=480 \
  --memory=8g --memory-swap=8g --read-only --tmpfs /tmp:rw,size=512m -v "$work:/demo:ro,Z" \
  -e HF_HOME=/demo/cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e HINDSIGHT_API_DATABASE_URL=postgresql://postgres@127.0.0.1:5432/demo -e HINDSIGHT_API_LLM_PROVIDER=none \
  -e HINDSIGHT_API_EMBEDDINGS_PROVIDER=local -e HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU=true \
  -e HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
  -e HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID=200 -e HINDSIGHT_API_WORKER_ENABLED=false \
  -e HINDSIGHT_API_AUDIT_LOG_ENABLED=false -e HINDSIGHT_API_LLM_TRACE_ENABLED=false \
  -e HINDSIGHT_API_OPERATION_CLEANUP_INTERVAL_SECONDS=0 -e HINDSIGHT_API_ATTACHMENT_SWEEP_INTERVAL_SECONDS=0 \
  -e HINDSIGHT_API_RETENTION_SWEEP_INTERVAL_SECONDS=0 -e HINDSIGHT_API_MENTAL_MODEL_REFRESH_TICK_SECONDS=0 \
  -e HINDSIGHT_API_CONSOLIDATION_RECONCILE_INTERVAL_SECONDS=0 --entrypoint nice "$api" -n 15 \
  python -B -u /demo/demo.py </dev/null
