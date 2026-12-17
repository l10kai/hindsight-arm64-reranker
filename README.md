# Hindsight ARM64 Reranker

English · [简体中文](README.zh-CN.md)

Self-hosting [Hindsight](https://github.com/hindsightai/hindsight/tree/v1.3.2) for agent memory on a small CPU-only server? A single `recall` request can take several seconds. **Reranking took most of that time on our four-core Arm server**: 9.21 seconds out of 9.46 for one long query.

Retrieval finds candidate memories. The `hs-rerank-1` cross-encoder then scores the query together with the full text of each candidate. In the examples below, the model processes all 200 pairs even though only a fraction fit in the response. A longer query adds work to every pair.

| Query length | Full FP32 recall | Time spent reranking in FP32 | V3 recall | Reduction in total time |
|---|---:|---:|---:|---:|
| Short · 19 tokens | 2.55 s | 2.43 s (95.2%) | 1.68 s | 34.0% |
| Long · 222 tokens | 9.46 s | 9.21 s (97.4%) | 5.45 s | 42.4% |

**This project accelerates the same reranker without shrinking the candidate set or truncating text.** V3 uses Arm INT8 dot products (SDOT) for selected projections, then rechecks candidates that could affect the response in FP32. Only 31 and 28 candidates needed a second pass in these examples. Both responses contained the same memories in the same order as full FP32.

**How to read these numbers:** Historical development measurements on a four-core Oracle Cloud Ampere A1. We ran one paired comparison per synthetic query after warm-up, with identical inputs within each pair, 200 candidates and a 1,024-token response budget. Total time runs from the local HTTP client sending the request to parsing the response over container loopback. Reranking is part of that total. The baseline is our optimized FP32 implementation (V1 / opt228), not stock Hindsight. Percentages use unrounded timings. These examples are not averages or guarantees of speed or ranking agreement.

## Where it fits

This is an independent, recall-only component for Hindsight v1.3.2 on four-core Linux ARM64 (Neoverse N1 with ASIMDDP). **It does not replace the full Hindsight server.** It supports one trusted local caller and one dedicated bank in an isolated environment. It provides no multi-tenant authentication, write service or live migration.

- Have a compatible server? [Compare V3 and FP32 on Arm](#run-a-recall-on-four-arm-cores).
- No Arm server? [Run the offline tests](#start-from-source) on Windows or Linux.

## How a request works

1. Keep upstream retrieval and fusion with a `mid` cap of 200. Reject requests with fewer than 200 candidates rather than lowering thresholds. Reject overlong pairs instead of truncating them.
2. **V3** scores every candidate, combines ranking signals and selects memories within 1,024 tokens. It rechecks the top 16, every selected memory and plausible challengers in FP32, then repeats after reordering or backfilling.
3. Review up to 48 candidates initially, sharing 16 additional slots across later rounds, with at most four rounds total. If a limit is exceeded or scores are unreliable, **V1** recomputes all 200 in FP32 using the original batch shapes. Queuing, review and fallback share a 60-second server deadline. The client must enforce its own total timeout.
   If all scores fall in `[0, 1]` initially or after a review round, the scale is ambiguous. The worker falls back with `ambiguous_scale`. For challenger bounds it always adds the margin to raw logits before converting to probabilities.
4. Before responding, recheck bank access, record and source-chain versions, result order and text. Return only `id`, `text` and `type` within budget. The headers `x-a1-route`, `x-a1-scored` and `x-a1-fallback` report the route, candidate count and fallback reason.

Quantization can change the ranking. Review does not guarantee FP32 equivalence, and FP32 rankings are not ground truth. The component does not decide which of two conflicting memories is still valid.

## Start from source

Clone the repository:

```sh
git clone https://github.com/l10kai/hindsight-arm64-reranker.git
cd hindsight-arm64-reranker
```

Run the offline checks on Windows or Linux with **Python 3.11+**. No model, database or third-party packages are needed:

```sh
python -B -m unittest discover -s tests
python -B runtime/candidate.py --help
```

The tests cover review, backfilling, fallback, batch order, timeouts and cancellation without running a neural network. The [review logic](runtime/review_control.py) and [four-core scheduler](runtime/batching.py) are standalone. The [model adapter](runtime/precision.py) and [native kernel](runtime/dot.c) target the environment below.

### Run a recall on four Arm cores

Use Linux AArch64 (Neoverse N1 with ASIMDDP), rootless Podman 5, GCC/OpenMP, GNU patch, binutils, coreutils and Bash. Allow about 10 GiB of available memory and disk space for both images and models. Initial setup needs network access. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) on a dedicated build machine, then run from the repository root:

```bash
podman pull "$(awk '/^FROM / {print $2}' baseline/Containerfile)"
podman pull docker.io/pgvector/pgvector@sha256:9bfe4cf3b6d4ee50bf19d3f4f76885f473eb1223e22d367ff110e99f5f90fc13
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
files=(config.json config_sentence_transformers.json sentence_bert_config.json tokenizer_config.json model.safetensors tokenizer.json)
hf download hindsight-ai/hs-rerank-1 "${files[@]}" --revision 6bc7caf42bfcd5873ed76309cd0785cb1f550f51 --cache-dir "$HF_HOME/hub"
hf download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 "${files[@]}" 1_Pooling/config.json modules.json sentencepiece.bpe.model special_tokens_map.json unigram.json --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --cache-dir "$HF_HOME/hub"
```

You can now disconnect from the network. Run `sh baseline/build.sh` once unless you already have a trusted image of this revision. The demo checks scoring, budget, fallback and result order. It does not reproduce the historical timings above.

```bash
bash demo.sh "$HF_HOME"
```

The [demo](demo.sh) copies and verifies only the required model files and compiles the SDOT kernel locally. It neither mounts the original cache nor publishes a host port. It seeds an empty disposable database with two sets of 220 synthetic records, then launches separate V3 and FP32 processes in sequence. Each looks for the same calibration fact in short records (`world`) and records with additional inspection notes (`experience`).

Every response must report `scored: 200`, fit within 1,024 tokens and contain the expected record. `fallback` reports full FP32 replay; `item_limit` means the review cap was exceeded. The demo fails if both V3 requests fall back. `same_order` compares the two routes for each set in the order above, not answer quality. On exit, the demo removes temporary containers, database and work directory but keeps the preloaded images and models.

If an image is missing, check both image digests above. `Unexpected snapshot` means the model files differ from the pinned revision. Set `A1_DEMO_IMAGE` only to a trusted opt228 image you built. The demo does not accept external databases or custom corpora.

### Integrate with a trusted parent process

Use the [pinned image](baseline/Containerfile) and models above. To manage your own listening socket and dedicated database, first compile the runtime kernel:

```sh
gcc -O3 -mcpu=neoverse-n1 -fPIC -shared runtime/dot.c -o runtime/dot.so -lm
```

The [offline build](baseline/build.sh) extracts the upstream file, checks its digest before and after patching, compiles the NEON helpers and builds `localhost/hindsight-api:1.3.2-a1-opt228`. It refuses to overwrite an existing image. The image provides the Python environment, not this repository's `runtime/` directory. Mount that directory read-only with your locally compiled `dot.so`. Do not launch the image's default service. See `query` in the [parent process example](runtime/demo.py) for descriptor passing, not database provisioning.

- Run only in a private network namespace with `lo` and no external network. Provision a separate PostgreSQL/pgvector instance on the same loopback, a migrated dedicated bank and an offline model cache. Host loopback is not an isolation boundary.
- Set `HINDSIGHT_API_DATABASE_URL` to use a loopback IP, `HINDSIGHT_API_EMBEDDINGS_PROVIDER=local`, `HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `HINDSIGHT_API_LLM_PROVIDER=none` and `HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID=200`. Disable startup migrations, workers, background maintenance, auditing and LLM tracing. Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. See [candidate.py](runtime/candidate.py) for startup checks.
- Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` before starting Python to avoid nested parallelism across the four batch workers. Both V3 and FP32 refuse to start if either value is missing or not `1`.
- The trusted parent binds and listens on `127.0.0.1` inside the namespace, then passes the open descriptor to `python -B runtime/candidate.py --bank "$BANK" --route v3 --fd "$FD"`. `--fd` is not a port number. Use `--route fp` for FP32 without loading `dot.so`. Startup runs a real model self-test.

The only endpoint is `POST /v1/default/banks/{bank}/memories/recall`. Example request:

```json
{"query":"哪台设备需要校准？","budget":"mid","max_tokens":1024,"prefer_observations":true,"include":{"entities":null},"trace":false}
```

## Sources and licensing

- [Hindsight v1.3.2](https://github.com/hindsightai/hindsight/blob/v1.3.2/LICENSE) is MIT-licensed. We retain the [upstream copyright and license](baseline/LICENSE.upstream). The [patch](baseline/changes.patch) modifies batch scheduling, final-layer computation and Arm execution paths.
- Supply the pinned [hs-rerank-1](https://huggingface.co/hindsight-ai/hs-rerank-1/tree/6bc7caf42bfcd5873ed76309cd0785cb1f550f51) and [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) models at runtime. Their model cards list MIT and Apache-2.0 respectively. Images, models, data and experiment logs are not distributed with the source.
- Original code is under the [MIT License](LICENSE). Upstream notices and the terms for third-party models, images and dependencies still apply.

## Maintenance and releases

`main` is the only maintained branch. V1 and V3 are compute paths, not release versions. Submit small changes directly; open issues for defects or decisions that need tracking.

`main` contains development source, not a guarantee of target-machine validation. Before a source release, review licenses, history, commit identity and file inventory, then run the offline checks on a clean copy. For inference or build changes, verify V3, FP32 fallback and failure paths on the target using the same commit. Only tag an approved commit with an annotated `vX.Y.Z` tag. Release notes must identify compatible revisions, verifiable changes and known limitations. Nothing is uploaded automatically. If a release is faulty, withdraw the affected artifacts and revert to the last verified version without moving existing tags.
