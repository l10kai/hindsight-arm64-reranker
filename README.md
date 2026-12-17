<h1 align="center">Hindsight ARM64 Reranker</h1>

<p align="center">
  <strong>Accelerate Hindsight’s <code>hs-rerank-1</code> memory reranker on CPU-only ARM64 servers.</strong><br>
  Arm INT8 inference, the original model, all 200 candidates scored in full. No GPU required.
</p>

<p align="center">
  <img src="assets/reranking.svg" width="760" alt="Mean reranking time: 3.77 seconds, down 36.0% from optimized FP32 and 11.6% from oneDNN INT8.">
  <br><sub>4-core Ampere A1 · Mean reranking time over 26 development queries · Excludes retrieval and network time</sub>
</p>

<p align="center">
  <strong><a href="#quick-start">Quick start</a> · <a href="#performance">Results</a> · <a href="#how-it-works">How it works</a> · <a href="#custom-integration">API</a> · <a href="README.zh-CN.md">中文</a></strong>
</p>

## Performance

**Where does the time go when an agent recalls a memory?** On our four-core [Hindsight](https://github.com/hindsightai/hindsight/tree/v1.3.2) server, one long query took **9.46 seconds**. Reranking accounted for **9.21 seconds**. After retrieval, the cross-encoder reads the query alongside each candidate’s full text. A longer query adds work to every pair.

Compared with optimized FP32, our accelerated path (V3) saved about **0.87 seconds** on the short query and **4 seconds** on the long one.

| Query | FP32 | V3 | Saved |
|:--|--:|--:|--:|
| 19 tokens | 2.55 s | **1.68 s** | **34.0%** |
| 222 tokens | 9.46 s | **5.45 s** | **42.4%** |

Both pairs returned the same memories in the same order. These are **whole-request times**. The graphic above measures **reranking only** on a different set of queries.

<details>
<summary><strong>Method, configurations and limitations</strong></summary>

Both comparisons use historical measurements on a four-core Oracle Cloud Ampere A1. Each run scored 200 full-text candidates with a 1,024-token response budget. The FP32 baseline (V1 / opt228) is already optimized, not a stock Hindsight installation. Reductions use unrounded timings.

- **Graphic: one model, three CPU configurations.** The same 26 fixed candidate sets were scored with full FP32, PyTorch oneDNN dynamic INT8 and this project’s Arm SDOT INT8 (V3). Both INT8 paths include FP32 review. Timing covers scoring, ranking and budget selection, not retrieval, networking or model loading. oneDNN is a comparison, not a runtime option in this repository.
- **Table: two end-to-end comparisons.** After warm-up, each synthetic query ran once per route with identical inputs. Timing starts when the client sends a request over container loopback and ends after parsing the response. Reranking accounted for 95.2% and 97.4% of FP32 time. V3 rechecked 31 and 28 candidates respectively. These examples are neither averages nor latency guarantees.
- **Quality.** Quantization can change the ranking. Identical order does not establish correctness, and FP32 cannot determine which of two conflicting memories is current.

The 26 queries come from [TimlMemBench](https://github.com/lyirs/TimlMemBench/tree/447b195344a2feaf995176446379e60632831f94) (8), [MIRACL](https://huggingface.co/datasets/miracl/miracl) (8), [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (2) and [T²Ranking](https://huggingface.co/datasets/THUIR/T2Ranking) (8). We constructed the candidate sets; these are not official leaderboard results. [TimlMemBench license: CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

</details>

## How it works

1. **Keep native retrieval.** Preserve Hindsight’s retrieval and fusion order. The fixed `mid` workload rejects fewer than 200 candidates or inputs exceeding the model window. No padding the pool or truncating text.
2. **Score every candidate. Recheck the contenders.** The [Arm SDOT kernel](runtime/dot.c) accelerates selected projections with INT8. [FP32 review](runtime/review_control.py) covers the top 16, every memory within budget and candidates that could displace one of them. It repeats after reordering or backfilling.
3. **Fall back to full precision.** If the score scale is ambiguous or review exceeds its limits, recompute all 200 in FP32 using the original batch shapes. Before delivery, recheck bank access, record and source-chain versions, order and text.

> [!IMPORTANT]
> This is a **recall-only component for Hindsight v1.3.2**. It supports one trusted local caller and one dedicated bank in an isolated environment. It does not replace the full server or provide writes, multi-tenant authentication or live migration.

## Quick start

**First run: try a real recall on a dedicated ARM64 machine.** Use Linux ARM64 (Neoverse N1 with ASIMDDP), about 10 GiB of available memory, rootless Podman 5, the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and the build tools below.

<details>
<summary>Check prerequisites and first-run downloads</summary>

Run as a non-root user. Install Git, Bash, GCC/OpenMP, GNU patch, binutils, coreutils, awk and grep. Allow disk space for both images and models. The Podman check should print `true`.

```bash
uname -m                         # aarch64
grep -m1 -w asimddp /proc/cpuinfo
podman info --format '{{.Host.Security.Rootless}}'
command -v hf gcc patch objdump
```

First-time setup needs network access. The [demo script](demo.sh) pulls digest-pinned Hindsight and pgvector images, downloads only the required files from two pinned model revisions, verifies them and builds opt228 locally. Set `HF_HOME` to override the default `~/.cache/huggingface` cache. The recall containers themselves have no external network access.

</details>

```bash
git clone https://github.com/l10kai/hindsight-arm64-reranker.git
cd hindsight-arm64-reranker
bash demo.sh --quickstart
```

The script seeds a disposable database with two sets of 220 synthetic memories, then starts V3 and FP32 in sequence to find the same calibration fact. **No database URL or published host port is needed.** On exit, it removes the containers, temporary database and work directory, keeping the images and model cache. No persistent service is installed.

**What does success look like?** All four responses report `scored: 200`, fit within 1,024 tokens and contain the expected record. The final `same_order` compares the two routes for short records and records with inspection notes. If both V3 requests fall back, the script exits with an error. This is a functional check, not a reproduction of the historical timings.

<details>
<summary><strong>Already have the images and models? Run offline or troubleshoot setup</strong></summary>

```bash
bash demo.sh "${HF_HOME:-$HOME/.cache/huggingface}"
```

- `Image already exists`: quick start refuses to overwrite a local image. Use the offline command only if you trust that build. To build alongside it, set `export A1_DEMO_IMAGE=localhost/hindsight-api:demo-v3` to an unused local tag before quick start. Keep the same value for offline runs.
- `Unexpected snapshot`: check the model revisions and cache path. Do not bypass verification.
- `fallback: item_limit`: too many candidates needed review, so the worker scored the entire panel again in FP32.

</details>

<details>
<summary><strong>No ARM64 machine? Run offline checks on Windows or Linux</strong></summary>

Use Python 3.11+ from the repository root. No models, database or third-party packages are required.

```sh
python -B -m unittest discover -s tests
python -B runtime/candidate.py --help
```

These checks cover review, backfilling, fallback, [batch scheduling](runtime/batching.py), timeouts and cancellation without running a neural network.

</details>

## Custom integration

Use this path only if you manage your own listening socket and dedicated database. Prepare the images and models as above, then follow these steps in order.

<details>
<summary><strong>1　Prepare the image, native kernel and isolated network</strong></summary>

Use the [pinned base image](baseline/Containerfile). If you preloaded dependencies manually but have not built opt228, run `sh baseline/build.sh`. The [offline build](baseline/build.sh) checks the upstream file digest before and after patching, compiles the NEON helpers and builds `localhost/hindsight-api:1.3.2-a1-opt228`. It refuses to overwrite an existing image.

```sh
gcc -O3 -mcpu=neoverse-n1 -fPIC -shared runtime/dot.c -o runtime/dot.so -lm
```

The image provides the Python environment only. Mount `runtime/` read-only with your locally built `dot.so`. Do not launch the image’s default service.

Use a private network namespace with only `lo` and no external network. Provision a separate PostgreSQL/pgvector instance on that loopback, a migrated dedicated bank and an offline model cache. Host loopback is not an isolation boundary.

</details>

<details>
<summary><strong>2　Configure threads, models and database access</strong></summary>

Set these variables before starting Python. Both V3 and FP32 require the two thread counts to be `1` to avoid nested parallelism across the four batch workers.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HINDSIGHT_API_EMBEDDINGS_PROVIDER=local
export HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
export HINDSIGHT_API_LLM_PROVIDER=none
export HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID=200
```

Point `HINDSIGHT_API_DATABASE_URL` at the dedicated database using a loopback IP. Disable startup migrations, workers, background maintenance, auditing and LLM tracing. See the [startup checks](runtime/candidate.py) and [demo container configuration](demo.sh). Do not reuse the demo’s database seeding procedure.

</details>

<details>
<summary><strong>3　Launch from a trusted parent and call recall</strong></summary>

The parent binds and listens on `127.0.0.1` inside the namespace, then passes the open socket to the child. `--fd` is the inherited descriptor, not a port number. See `query` in the [parent process example](runtime/demo.py).

```sh
python -B runtime/candidate.py --bank "$BANK" --route v3 --fd "$FD"
```

Use `--route fp` for FP32 without loading `dot.so`. Startup runs a real model self-test. The only endpoint is `POST /v1/default/banks/{bank}/memories/recall`.

```json
{
  "query": "Which device needs calibration?",
  "budget": "mid",
  "max_tokens": 1024,
  "prefer_observations": true,
  "include": {"entities": null},
  "trace": false
}
```

Each result contains only `id`, `text` and `type` within budget. `x-a1-route`, `x-a1-scored` and `x-a1-fallback` report the route, candidate count and fallback reason.

The first review round covers up to 48 candidates. Later rounds share 16 extra slots, with four rounds total. If all scores fall in `[0, 1]` initially or after any round, the worker falls back with `ambiguous_scale`. Challenger bounds add the margin to raw logits before converting to probabilities. Queuing, review and fallback share a 60-second server deadline. Set a separate total timeout on the client.

</details>

## Sources and licensing

- Original code uses the [MIT License](LICENSE). [Hindsight v1.3.2](https://github.com/hindsightai/hindsight/blob/v1.3.2/LICENSE) is also MIT-licensed. We retain the [upstream notice](baseline/LICENSE.upstream). The [patch](baseline/changes.patch) modifies batch scheduling, final-layer computation and Arm execution paths.
- The model cards for [hs-rerank-1](https://huggingface.co/hindsight-ai/hs-rerank-1/tree/6bc7caf42bfcd5873ed76309cd0785cb1f550f51) and [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) list MIT and Apache-2.0 respectively. Images, models, data and experiment logs are not bundled. Third-party terms still apply.

<details>
<summary>Maintenance and releases</summary>

`main` is the only maintained branch. V1 and V3 are compute paths, not releases. Submit small changes directly; open issues for defects or decisions that need tracking.

`main` contains development source, not a guarantee of target-machine validation. Before release, review licenses, history, commit identity and file inventory, then run offline checks on a clean copy. For inference or build changes, verify V3, FP32 fallback and failure paths on the target with the same commit. Only tag an approved commit with an annotated `vX.Y.Z` tag. Release notes must identify compatible revisions, verifiable changes and known limitations. Nothing is uploaded automatically. Withdraw faulty artifacts and revert to the last verified version without moving existing tags.

</details>
