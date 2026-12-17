<h1 align="center">Hindsight ARM64 Reranker</h1>

<p align="center">
  <strong>在没有 GPU 的 ARM64 服务器上，加速 Hindsight 原生记忆重排模型 <code>hs-rerank-1</code>。</strong><br>
  用 Arm INT8 指令加速计算，保留原模型，完整打分 200 条候选，不截断正文。
</p>

<p align="center">
  <img src="assets/reranking.svg" width="760" alt="平均重排耗时降至 3.77 秒，比优化版 FP32 少 36.0%，比 oneDNN INT8 少 11.6%。">
  <br><sub>四核 Ampere A1 · 26 道开发题的平均重排耗时 · 不含检索和网络</sub>
</p>

<p align="center">
  <strong><a href="#quick-start">快速开始</a> · <a href="#performance">实测</a> · <a href="#how-it-works">原理</a> · <a href="#custom-integration">接入</a> · <a href="README.md">English</a></strong>
</p>

## <a name="performance"></a>性能对比

**一次记忆召回，时间花在哪里？** 在四核 CPU 上部署 [Hindsight](https://github.com/hindsightai/hindsight/tree/v1.3.2) 时，我们测到一次长查询用了 **9.46 秒**，其中 **9.21 秒**花在重排上。检索先找出候选记忆，重排模型再把查询和每条候选的全文放在一起打分。查询越长，重复处理这段文字的代价就越高。

下面比较优化版 FP32 和本项目的加速路径（V3）。短查询少等约 **0.87 秒**，长查询少等约 **4 秒**。

| 查询长度 | FP32 | V3 | 降幅 |
|:--|--:|--:|--:|
| 19 tokens | 2.55 秒 | **1.68 秒** | **34.0%** |
| 222 tokens | 9.46 秒 | **5.45 秒** | **42.4%** |

两组对照均返回了相同的记忆，顺序也一致。这里量的是**完整请求**，首图量的是**重排阶段**，两组数据不能混算。

<details>
<summary><strong>测试方法、配置差异与结果局限</strong></summary>

两组都是四核 Oracle Cloud Ampere A1 上的历史开发实测。每次都对 200 条候选全文打分，返回预算为 1024 tokens。基线是已经优化的 FP32 实现（V1 / opt228），不是上游默认安装。降幅按未舍入的耗时计算。

- **首图：同一模型，三种 CPU 配置。** 用相同的 26 组固定候选，比较全量 FP32、PyTorch oneDNN 动态 INT8 和本项目的 Arm SDOT INT8（V3）。两条 INT8 路径都含 FP32 复核。计时从候选打分到排序和预算筛选，不含检索、网络或模型加载。oneDNN 仅用于对照，不是本仓的启动选项。
- **上表：两次端到端对照。** 预热后，短、长合成查询各做一次配对测试，计时从容器内回环 HTTP 客户端发出请求到解析响应。FP32 重排分别占总耗时的 95.2% 和 97.4%；V3 分别复核了 31 条和 28 条。单次样例不是平均值或延迟承诺。
- **质量边界。** 量化可能改变排序。同序不等于答案正确，FP32 也不能判定相互矛盾的记忆哪条仍然有效。

26 道开发题取自 [TimlMemBench](https://github.com/lyirs/TimlMemBench/tree/447b195344a2feaf995176446379e60632831f94)（8）、[MIRACL](https://huggingface.co/datasets/miracl/miracl)（8）、[LongMemEval](https://github.com/xiaowu0162/LongMemEval)（2）和 [T²Ranking](https://huggingface.co/datasets/THUIR/T2Ranking)（8）。我们重新构造了候选集，结果不是官方榜单成绩。[TimlMemBench 许可：CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

</details>

## <a name="how-it-works"></a>工作原理

1. **保留原检索。** 沿用 Hindsight 的检索与融合顺序。固定使用 `mid`，不足 200 条不降低阈值补数；超过模型窗口不截断正文。这两种情况都拒绝请求。
2. **全量打分，选择性复核。** [Arm SDOT 内核](runtime/dot.c)用 INT8 加速部分矩阵运算。[复核逻辑](runtime/review_control.py)再用 FP32 检查前 16 名、预算内的记忆以及有机会挤进来的候选。换序或补位后再检查。
3. **必要时整批重算。** 分数尺度不明确或复核超限时，按原批次形状用 FP32 重算全部 200 条。返回前复验授权、记录与来源链版本、顺序和正文。

> [!IMPORTANT]
> 这是面向 **Hindsight v1.3.2** 的只读召回组件，适用于隔离环境中的一个受信任本地调用方和一个专用 bank。不替代完整服务，不提供写入、多租户鉴权或线上迁移。

## <a name="quick-start"></a>快速开始

**第一次使用：在独立的 ARM64 主机上跑通一次真实召回。** 准备 Linux ARM64（Neoverse N1，支持 ASIMDDP）、约 10 GiB 可用内存、rootless Podman 5、[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 和下列构建工具。

<details>
<summary>环境检查与首次下载</summary>

用普通用户运行，需要 Git、Bash、GCC/OpenMP、GNU patch、binutils、coreutils、awk、grep 和足够存放镜像及模型的磁盘。`podman info` 应显示 rootless 为 `true`。

```bash
uname -m                         # aarch64
grep -m1 -w asimddp /proc/cpuinfo
podman info --format '{{.Host.Security.Rootless}}'
command -v hf gcc patch objdump
```

首次准备需要联网。[演示脚本](demo.sh)拉取固定摘要的 Hindsight 和 pgvector 镜像，只下载两个模型所需的指定版本文件，校验后在本机构建 opt228。模型缓存默认在 `~/.cache/huggingface`，可以预先设置 `HF_HOME`。实际召回在无外网的临时容器内运行。

</details>

```bash
git clone https://github.com/l10kai/hindsight-arm64-reranker.git
cd hindsight-arm64-reranker
bash demo.sh --quickstart
```

脚本会创建临时空库，写入两组各 220 条合成记忆，依次启动 V3 和 FP32 查询同一条校准信息。**无需提供数据库地址，不开放宿主机端口。** 退出时清理容器、临时数据库和工作目录，保留镜像和模型缓存。它不会安装常驻服务。

**怎么判断成功？** 四次响应都应显示 `scored: 200`，返回不超过 1024 tokens 并命中预设记录。最后的 `same_order` 分别比较短记录和带巡检说明的记录是否同序。两次 V3 都回退时，脚本会以失败退出。这个演示验证功能，不复现上面的历史计时。

<details>
<summary><strong>已有镜像和模型？离线重跑或排查启动失败</strong></summary>

```bash
bash demo.sh "${HF_HOME:-$HOME/.cache/huggingface}"
```

- `Image already exists`：快捷模式拒绝覆盖同名镜像。确认已有构建可信后，可用上面的离线命令。想保留旧镜像、另建一份时，先用 `export A1_DEMO_IMAGE=localhost/hindsight-api:demo-v3` 指定未占用的本地标签，再运行快捷命令。离线重跑继续用同一标签。
- `Unexpected snapshot`：核对模型修订和缓存目录，不要跳过校验。
- `fallback: item_limit`：本次复核候选过多，已改用全量 FP32，不是少算了候选。

</details>

<details>
<summary><strong>没有 ARM64 机器？在 Windows 或 Linux 上离线检查</strong></summary>

在仓库根目录使用 Python 3.11+，不需要模型、数据库或第三方包：

```sh
python -B -m unittest discover -s tests
python -B runtime/candidate.py --help
```

这些检查覆盖复核、补位、回退、[批次调度](runtime/batching.py)、超时和取消，不执行神经网络。

</details>

## <a name="custom-integration"></a>自定义接入

仅在需要管理自己的监听套接字和独立数据库时使用。先完成上面的镜像和模型准备，再按顺序展开以下步骤。

<details>
<summary><strong>1　准备镜像、原生内核与隔离环境</strong></summary>

使用[固定基础镜像](baseline/Containerfile)。若手动预置了依赖且尚未构建 opt228，运行 `sh baseline/build.sh`。[构建脚本](baseline/build.sh)离线核对补丁前后摘要，编译 NEON 辅助库并构建 `localhost/hindsight-api:1.3.2-a1-opt228`，不会覆盖同名镜像。

```sh
gcc -O3 -mcpu=neoverse-n1 -fPIC -shared runtime/dot.c -o runtime/dot.so -lm
```

镜像只提供 Python 环境。将 `runtime/` 连同本机编译的 `dot.so` 只读挂入容器，不要直接启动镜像的默认服务。

使用仅有 `lo`、无外网的私有网络命名空间。提前准备同一回环内的独立 PostgreSQL/pgvector、已迁移的专用 bank 和离线模型缓存。宿主机回环不是隔离边界。

</details>

<details>
<summary><strong>2　设置线程、模型和数据库</strong></summary>

启动 Python 前设置以下变量。V3 和 FP32 都要求两个线程数为 `1`，避免四个批处理线程各自再开多线程。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HINDSIGHT_API_EMBEDDINGS_PROVIDER=local
export HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
export HINDSIGHT_API_LLM_PROVIDER=none
export HINDSIGHT_API_RERANKER_MAX_CANDIDATES_MID=200
```

将 `HINDSIGHT_API_DATABASE_URL` 指向专用库，主机使用回环 IP。关闭启动迁移、worker、后台维护、审计和 LLM 跟踪。参见[启动检查](runtime/candidate.py)和[演示容器配置](demo.sh)，不要复用演示的建库流程。

</details>

<details>
<summary><strong>3　由受信父进程启动并调用 recall</strong></summary>

父进程在命名空间内绑定并监听 `127.0.0.1`，把打开的套接字传给子进程。`--fd` 是继承的描述符，不是端口号。参考[父进程示例](runtime/demo.py)中的 `query`。

```sh
python -B runtime/candidate.py --bank "$BANK" --route v3 --fd "$FD"
```

纯 FP32 对照使用 `--route fp`，不加载 `dot.so`。启动会实际调用模型自检。唯一入口：`POST /v1/default/banks/{bank}/memories/recall`。

```json
{
  "query": "哪台设备需要校准？",
  "budget": "mid",
  "max_tokens": 1024,
  "prefer_observations": true,
  "include": {"entities": null},
  "trace": false
}
```

响应只包含预算内的 `id`、`text`、`type`。`x-a1-route`、`x-a1-scored`、`x-a1-fallback` 分别标明路线、打分数和回退原因。

首轮最多复核 48 条，后续共享 16 条余量，总计最多四轮。快算或任一轮回填后全部分数落入 `[0, 1]` 时，以 `ambiguous_scale` 整批回退。估算竞争上界时，先在原始分数上加余量，再转为概率。排队、复核和回退共享服务端 60 秒时限；客户端另须限制总用时。

</details>

## 来源与许可

- 原创代码采用 [MIT 许可证](LICENSE)。[Hindsight v1.3.2](https://github.com/hindsightai/hindsight/blob/v1.3.2/LICENSE) 同样使用 MIT，保留[上游版权声明](baseline/LICENSE.upstream)。[补丁](baseline/changes.patch)修改批调度、末层计算和 Arm 执行路径。
- [hs-rerank-1](https://huggingface.co/hindsight-ai/hs-rerank-1/tree/6bc7caf42bfcd5873ed76309cd0785cb1f550f51) 和 [多语 MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) 的模型卡分别标注 MIT 和 Apache-2.0。源码不附带镜像、模型、数据或实验原账，外部依赖适用各自条款。

<details>
<summary>维护与版本</summary>

`main` 是唯一维护主线，V1、V3 是计算路线，不是发布版本。小改动直接提变更，只有需要持续追踪的缺陷或决策才开 Issue。

`main` 提供开发源码，不代表已通过目标机验收。发布前核对许可、历史、提交身份和文件清单，在干净副本执行离线检查；涉及推理或构建时另用同一提交在目标机核实 V3、FP32 回切和失败路径。获批后才给该提交打 `vX.Y.Z` 注解标签，发布说明列出兼容修订、可验证的变化和已知限制。没有自动上传步骤。发现问题时撤下受影响的分发物，回到上一个已验证版本，不移动旧标签。

</details>
