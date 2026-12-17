# Hindsight ARM64 Reranker

[English](README.md) · 简体中文

在配置一般、没有 GPU 的服务器上部署 [Hindsight](https://github.com/hindsightai/hindsight/tree/v1.3.2)，智能体每次召回记忆（`recall`）都可能要等好几秒。**在我们的四核 Arm 服务器上，最耗时的是重排。** 一次长查询总共用了 9.46 秒，光是给候选记忆重新打分就用了 9.21 秒。

为什么这么久？检索先找出候选记忆，重排模型 `hs-rerank-1` 再把查询和每条候选的全文放在一起打分。下面的测试中，即使最后只返回少量记忆，模型也要处理全部 200 对输入。查询越长，每一对要处理的文本就越多。

| 查询长度 | 全量 FP32 召回总耗时 | 其中用于重排 | 本项目 V3 召回总耗时 | 总耗时减少 |
|---|---:|---:|---:|---:|
| 短查询 · 19 tokens | 2.55 秒 | 2.43 秒（95.2%） | 1.68 秒 | 34.0% |
| 长查询 · 222 tokens | 9.46 秒 | 9.21 秒（97.4%） | 5.45 秒 | 42.4% |

**本项目加速的是同一个模型，不靠换小模型、减少候选或截断正文。** V3 用 Arm 的 INT8 点积指令（SDOT）加速部分计算，再用 FP32 复核可能影响返回结果的候选。上面两次查询分别只需复核 31 条和 28 条，最终返回的记忆及顺序均与全量 FP32 一致。

**数字怎么读：** 这是四核 Oracle Cloud Ampere A1 上的一组历史开发实测。预热后，短、长合成查询各跑一次对照，每组使用相同的 200 条候选，返回预算为 1024 tokens。总耗时从容器内回环 HTTP 客户端发出请求到解析响应，重排是其中一个阶段。基线是本项目已优化的 FP32 实现（V1 / opt228），不是上游默认安装。百分比按未舍入的计时计算。这两个样例不代表平均性能，也不保证其他查询同序。

## 适用范围

这是针对 Hindsight v1.3.2 的独立 `recall` 组件，目标环境是四核 Linux ARM64（Neoverse N1，支持 ASIMDDP）。**不替代完整的 Hindsight 服务。** 仅支持隔离环境中的一个受信任本地调用方和一个专用 bank，不提供多租户鉴权、写入服务或线上迁移。

- 想在目标机比较两条路线？从[四核 Arm 演示](#在四核-arm-上跑通一次召回)开始。
- 没有 Arm 服务器？可以先在 Windows 或 Linux 上[运行离线测试](#从源码开始)。

## 一次请求如何处理

1. 上游按原规则检索，`mid` 上限为 200。固定负载接口不足 200 条就拒绝；不降低阈值补数，超出模型窗口不截断。
2. **V3** 用 Arm SDOT 做部分投影的 INT8 计算，对全部候选打分。按综合排序和 1024 token 预算装箱，复核前 16 名、可见项和有竞争力的候选；换序或补位后再检查。
3. 首轮最多复核 48 条，后续共享 16 条余量，最多四轮。超限或分数不可信时，按原批形整批回到 **V1**（同模型的 opt228 FP32 实现）。排队、复核和回退共用服务端 60 秒时限，客户端另须限制总用时。
   若初始快算或某轮复核回填后的全部分数都在 `[0, 1]` 内，无法区分原始分数与概率，整批回退并标记 `ambiguous_scale`。估算竞争候选的上界时，始终在原始分数上加余量后再转换为概率。
4. 返回前复验 bank 授权、记录与来源链版本、实际交付顺序和正文。只返回预算内的 `id`、`text`、`type`。`x-a1-route`、`x-a1-scored`、`x-a1-fallback` 标明路线、打分数与回退原因。

量化可能改变排序。复核不保证与 FP32 数学等价，V1 的排序也不是标准答案。本组件不判断相互矛盾的记忆哪条仍然有效。

## 从源码开始

克隆仓库并进入项目目录：

```sh
git clone https://github.com/l10kai/hindsight-arm64-reranker.git
cd hindsight-arm64-reranker
```

Windows、Linux 都可用 **Python 3.11+** 离线执行以下检查，无需模型、数据库或第三方包：

```sh
python -B -m unittest discover -s tests
python -B runtime/candidate.py --help
```

这些测试覆盖复核补位、回退、批次顺序、超时和取消，不执行神经网络。[复核控制](runtime/review_control.py)与[四核调度](runtime/batching.py)可独立阅读；[模型适配](runtime/precision.py)和[原生内核](runtime/dot.c)只面向下述目标环境。

### 在四核 Arm 上跑通一次召回

需要 Linux AArch64（Neoverse N1、ASIMDDP）、rootless Podman 5、GCC/OpenMP、GNU patch、binutils、coreutils、Bash，以及能容纳两个镜像和模型的磁盘。为演示留出约 10 GiB 可用内存。首次准备需要联网；在专用构建机上安装 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 后从仓库根执行：

```bash
podman pull "$(awk '/^FROM / {print $2}' baseline/Containerfile)"
podman pull docker.io/pgvector/pgvector@sha256:9bfe4cf3b6d4ee50bf19d3f4f76885f473eb1223e22d367ff110e99f5f90fc13
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
files=(config.json config_sentence_transformers.json sentence_bert_config.json tokenizer_config.json model.safetensors tokenizer.json)
hf download hindsight-ai/hs-rerank-1 "${files[@]}" --revision 6bc7caf42bfcd5873ed76309cd0785cb1f550f51 --cache-dir "$HF_HOME/hub"
hf download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 "${files[@]}" 1_Pooling/config.json modules.json sentencepiece.bpe.model special_tokens_map.json unigram.json --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --cache-dir "$HF_HOME/hub"
```

之后可以断网。首次构建运行 `sh baseline/build.sh`，已有同版可信镜像则跳过。下面的演示用于核对打分数、预算、回退和交付顺序，不复现上表的历史计时：

```bash
bash demo.sh "$HF_HOME"
```

[演示](demo.sh)只复制并校验所需模型文件，现场编译 SDOT，不挂载原缓存、不开宿主机端口。它在临时空库写入两组各 220 条合成记录，依次启动独立 V3 和 FP32 进程，分别在简短条目（`world`）和带巡检说明的条目（`experience`）中查找同一条校准信息。每次须返回 `scored: 200`、不超过 1024 tokens，且交付包含预设记录。`fallback` 表示是否整批回退，`item_limit` 表示复核条数超限；若两次 V3 都回退，演示失败。`same_order` 按上述两组顺序列出两路交付是否同序，不自动判定质量。退出时移除临时容器、数据库和工作目录，保留预置镜像和模型。单个例子不证明整体质量或性能。

缺少镜像时先核对上面两个镜像摘要；`Unexpected snapshot` 表示模型文件与固定版本不符。可用 `A1_DEMO_IMAGE` 指定自行构建的可信 opt228 镜像，不要使用任意同名镜像。演示不接收外部数据库或自定义语料。

### 接入自己的受信父进程

使用上述 [固定镜像](baseline/Containerfile) 和模型。若要自行管理监听套接字和专用数据库，先单独编译运行目录中的内核：

```sh
gcc -O3 -mcpu=neoverse-n1 -fPIC -shared runtime/dot.c -o runtime/dot.so -lm
```

[构建脚本](baseline/build.sh)离线提取上游文件，校验补丁前后摘要，编译 NEON 辅助库并构建 `localhost/hindsight-api:1.3.2-a1-opt228`，拒绝覆盖同名镜像。镜像提供基础 Python 环境，不包含本仓的 `runtime/`；将该目录连同本机编译的 `dot.so` 只读挂入容器。不要直接运行镜像的默认服务。参考[父进程示例](runtime/demo.py)的 `query` 函数传递描述符，不要复用演示的建库流程。

- 只在无外网、仅有 `lo` 的私有网络命名空间运行。提前准备同一回环内的独立 PostgreSQL/pgvector、已迁移的专用 bank 和离线模型缓存。宿主机回环不是隔离边界。
- 按上游环境变量设置 `HINDSIGHT_API_DATABASE_URL`（使用回环 IP）、`HINDSIGHT_API_EMBEDDINGS_PROVIDER=local`、`HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`、`HINDSIGHT_API_LLM_PROVIDER=none`、`HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID=200`。关闭启动迁移、worker、后台维护任务、审计与 LLM 跟踪；设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`。启动条件见 [candidate.py](runtime/candidate.py)。
- 在启动 Python 前设置 `OMP_NUM_THREADS=1` 和 `OPENBLAS_NUM_THREADS=1`，避免四个批处理线程各自再开启多线程计算。V3 和 FP32 都要求这两项，缺失或值不是 `1` 时拒绝启动。
- 受信父进程在命名空间内绑定并监听 `127.0.0.1`，把已打开的描述符传给 `python -B runtime/candidate.py --bank "$BANK" --route v3 --fd "$FD"`。`--fd` 不是端口号。纯 FP32 对照使用 `--route fp`，不加载 `dot.so`。启动会实际调用模型自检。

唯一入口为 `POST /v1/default/banks/{bank}/memories/recall`，例如：

```json
{"query":"哪台设备需要校准？","budget":"mid","max_tokens":1024,"prefer_observations":true,"include":{"entities":null},"trace":false}
```

## 来源与许可

- [Hindsight v1.3.2](https://github.com/hindsightai/hindsight/blob/v1.3.2/LICENSE) 使用 MIT。保留[原版权与许可声明](baseline/LICENSE.upstream)；[补丁](baseline/changes.patch)修改批调度、末层计算及 Arm 执行路径。
- 运行时自行准备固定修订的 [hs-rerank-1](https://huggingface.co/hindsight-ai/hs-rerank-1/tree/6bc7caf42bfcd5873ed76309cd0785cb1f550f51)（模型卡标注 MIT）和 [MiniLM 多语嵌入](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42)（模型卡标注 Apache-2.0）。不随源码分发镜像、模型、数据或实验记录。
- 本项目原创代码采用 [MIT 许可证](LICENSE)。上游代码保留其版权声明；本许可不替代外部模型、镜像和依赖各自的使用条款。

## 维护与版本

`main` 是唯一维护主线。V1、V3 是计算路线，不是发布版本。小改动直接提变更，只有需要持续追踪的缺陷或决策才开 Issue。

`main` 提供开发源码，不代表已通过目标机验收。发布源码版本前，先核对许可、历史、提交身份和文件清单，在干净副本执行离线检查；涉及推理或构建时另用同一提交在目标机核实 V3、FP32 回切和失败路径。获批后才给该提交打 `vX.Y.Z` 注解标签，发布说明列出兼容修订、可验证的变化和已知限制。没有自动上传步骤。发现问题时撤下受影响的分发物，回到上一个已验证版本，不移动旧标签。
