# voxcpm-eks-async-tts

在 Amazon EKS 上运行 [VoxCPM2](https://github.com/OpenBMB/VoxCPM) 中英双语声音克隆 TTS 的**异步、GPU 按需唤醒（scale-to-zero）**参考实现。

客户端提交文本 → 服务端入队 → KEDA 感知队列唤起 Job → Karpenter 拉起 GPU 节点 → 从 S3 高速加载权重推理 → 结果写入 S3 → SNS 邮件通知下载链接。没有请求时 GPU 节点数为 0。

## 架构

```mermaid
flowchart LR
  CLI["mkv CLI<br/>(SigV4)"] -->|POST /jobs| APIGW["API Gateway<br/>HTTP API (IAM auth)"]
  APIGW --> Submit["Lambda submit"]
  Submit --> DDB[("DynamoDB<br/>mkv-jobs")]
  Submit --> SQS[["SQS mkv-jobs"]]
  SQS -. queue depth .-> KEDA["KEDA ScaledJob<br/>(Pod Identity)"]
  KEDA --> Job["Job tts-worker"]
  Job -. pending pod .-> KP["Karpenter<br/>g6.2xlarge ▶ g6.xlarge ▶ g6.4xlarge<br/>▶ Spot g6.*"]
  Job -->|s5cmd| S3M[("S3 models/<br/>→ 本地 NVMe")]
  Job --> S3O[("S3 outputs/")]
  Job --> DDB
  Job --> SNS["SNS → e-mail"]
  SNS -->|"/dl/{job}/{token}"| DL["Lambda download<br/>302 → 5 分钟 presigned URL"]
  SQS -->|3 次失败| DLQ[["DLQ"]] --> DLQFn["Lambda dlq<br/>标记 FAILED + 通知"]
```

| 关注点 | 设计 |
|---|---|
| 冷启动 | 镜像 SOCI parallel-pull；权重放同区域 S3，s5cmd 并行 ranged GET 到实例 NVMe（RAID0），~5 GB 约 20 s；`torch.compile` 产物缓存到 S3 |
| GPU 选型 | NodePool 权重：g6.2xlarge(60) 优先，ICE 时依次回退 g6.xlarge(50)、g6.4xlarge(40)，均为 On-Demand；最后回退 Spot(30, g6.x/2x/4xlarge，中断时 SIGTERM + SQS 重投)；空闲 2 min 回收 |
| 可靠性 | 条件写状态机（PENDING→RUNNING→DONE/FAILED）、SQS visibility heartbeat、最多 3 次投递后进 DLQ、SIGTERM 优雅退出 |
| 安全 | API IAM 鉴权；下载链接为每任务 256-bit token（仅存 sha256，3 天有效，路由级限流）；EKS Pod Identity + session tag 条件；PSA restricted、只读根文件系统、非 root；镜像 digest 固定、依赖 hash 锁定；cdk-nag AwsSolutions 零违规 |

## 实测（ap-southeast-5，g6.2xlarge / NVIDIA L4，`OPTIMIZE=true`）

| 阶段 | 耗时 |
|---|---|
| 提交 → KEDA 创建 Job | ~30 s |
| Karpenter 创建 NodeClaim → 节点 Ready | ~35–70 s |
| 节点 Ready → 容器启动（4.7 GB 镜像） | ~60–90 s |
| 权重 S3 → NVMe（4.96 GB） | 19.5 s |
| 模型加载 + `torch.compile`（无缓存） | 116 s |
| 声音注册（ASR 10.4 s + 预览推理 9.5 s） | ~20 s |
| **热请求**：17.4 s 音频 | 端到端 18.1 s（RTF ≈ 1.0） |

> 区域 GPU 容量紧张时会遇到 `InsufficientInstanceCapacity`，Karpenter 会依次回退 g6.xlarge、g6.4xlarge、Spot 并在 ICE 缓存过期后重试，任务不会丢失（消息留在队列中）。

## 前置条件

- 一个已安装 **Karpenter v1** 与 **KEDA 2.x** 的 EKS 集群，且已有一个名为 `gpu` 的 EC2NodeClass（渲染脚本从中复制 AMI / 子网 / 安全组 / 节点角色），集群启用 EKS Pod Identity Agent
- 区域内可用 g6 实例配额
- 工具：AWS CLI v2、Node.js 20+、Docker buildx、kubectl、Python 3.12+、[uv](https://github.com/astral-sh/uv)

> 代码中默认区域为 `ap-southeast-5`、集群名 `qwen-vl`（见 `infra/cdk.json` 与 `scripts/`），部署到其他环境请相应修改。

## 部署

```bash
# 0) Python 环境（CLI + 测试）
uv venv && uv pip install -e '.[dev]'

# 1) 基础设施（S3 / SQS / DynamoDB / SNS / ECR / API / Pod Identity）
cd infra && npm ci
MKV_NOTIFY_EMAIL=you@example.com npx cdk deploy MakeYourVoice   # 或 -c notifyEmail=...
cd ..                                                            # 然后在邮箱中确认 SNS 订阅

# 2) 同步固定 revision 的模型权重到项目 bucket（sha256 对照 HF LFS 校验）
uv run --no-project --with 'huggingface_hub>=0.34,<2' python -I scripts/sync_models.py \
  --bucket <BucketName> --workdir /path/with/10GB/free

# 3) 构建并推送 worker 镜像（linux/amd64，记录 digest）
./scripts/build_push.sh

# 4) 渲染并部署 k8s 资源（先 kubectl diff，确认后 apply；首次需重启 keda-operator 以获取 Pod Identity 凭证）
aws eks update-kubeconfig --name qwen-vl --region ap-southeast-5 --kubeconfig .kube-qwen-vl
./scripts/deploy_k8s.sh --restart-keda
```

首个任务完成后，worker 会把 `torch.compile` 缓存写到 `compile-cache-staging/`。worker 对正式前缀只读，需人工检查后提升：

```bash
./scripts/promote_compile_cache.sh <image-tag>   # 显示文件清单 / 扩展名分布 / sha256，确认后复制
```

## 在本地笔记本使用 CLI

```bash
# 安装（只依赖 boto3 + click）
pipx install "git+https://github.com/zhuangyq008/voxcpm-eks-async-tts.git"
# 或: uv tool install "git+https://github.com/zhuangyq008/voxcpm-eks-async-tts.git"

# 凭证：任意 AWS 凭证方式均可（aws configure / SSO / AWS_PROFILE），
# 给该 IAM user/role 挂上 stack 输出的最小权限策略 CliPolicyArn（mkv-cli-access）
mkv configure                     # 从 CloudFormation 输出发现 API 地址与 bucket，缓存到 ~/.config/mkv/

# 注册自己的声音（自动挑选 8–18 s 干净片段 + ASR 转写），完成后邮件附预览
mkv voice enroll me --from ./my-record.m4a            # 也支持 s3://bucket/key
mkv voice show me                                     # 检查转写
mkv voice set-transcript me "与参考音频逐字一致的文本"   # 转写有误时修正（影响克隆质量）

# 合成
mkv say --voice me "大家好，今天介绍一下这个方案。Let's get started!"
mkv say --voice me --style "语速稍慢，轻松随意" --pause-ms 600 --wait -o out.wav -f script.txt
mkv status <job_id>
mkv get <job_id> -o out.wav
```

`mkv-cli-access` 只包含：`execute-api:Invoke`（`POST /jobs`、`GET /jobs/*`）、本 stack 的 `cloudformation:DescribeStacks`、`s3:PutObject`（`uploads/*`、`voices/*/profile.json`）、`s3:GetObject`（`outputs/*`、`voices/*/profile.json`）、`s3:ListBucket`（仅 `voices/` 前缀）。`--from s3://...` 读取的源对象需调用者自身有读权限。

### 文本技巧（VoxCPM2）

- 停顿：标点与省略号（`……`）自然停顿；精确停顿用 `--pause-ms`（按句切分后插入静音）
- 非语言标签：`[laughing]`、`[sigh]`、`[Uhm]`、`[Shh]`、`[Question-ah]` 等
- 风格：`--style "…"`（风格指令 + 参考音色，controllable 模式）；不加风格时使用参考音频 + 转写（ultimate cloning，音色最像）

## 开发

```bash
.venv/bin/python -m pytest          # 单元 + 集成测试（moto），覆盖率 ≥ 80%
.venv/bin/ruff check .
cd infra && npx jest && npx cdk synth --quiet   # CDK 断言 + cdk-nag
```

目录：`src/mkv_common`（schema/token）、`src/mkv_lambdas`、`src/mkv_worker`、`src/mkv_cli`、`infra/`（CDK TS）、`k8s/templates/`、`worker/`（Dockerfile + hash 锁定依赖）、`scripts/`。

## 已知限制

- 单用户 PoC：未启用 S3 访问日志 / WAF；`/dl` 路由限流为全局
- `--pause-ms` 依赖句子切分，极短片段会合并到相邻句
- 基础镜像中仍有 Debian 尚未修复的 CVE（perl、libtiff），worker 不解码视频流且不调用 perl；请定期重建镜像
- 模型许可以 [VoxCPM](https://github.com/OpenBMB/VoxCPM) 与 [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) 上游为准；请仅克隆你本人或已获授权的声音
