# SaSe 实验与服务器迁移归档

归档日期为 2026 年 12 月 11 日。此版本包含 SaSe Core、Pi 与 Hermes 插件、已批准技能、实验执行器和正式逐场成绩。Git 标签为 `archive-shichao-20261211`。[GitHub 归档版本](https://github.com/Shichaoxx/SaSe/tree/archive-shichao-20261211)

截至 2026 年 12 月 9 日，SaSe 已完成 1,250 场航空和 12 场零售正式对照。每场使用官方 `EvaluationType.ALL` 复评。归档中的每一行对应一个唯一的领域、客服模型、题号与策略。CSV 保留终局、DB、COMMUNICATE 和局部指标的分子分母；JSON 保留运行参数、模型权重、来源文件 SHA-256 和严格配对统计。[逐场成绩 CSV](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/data/tau2-official-scores.csv) · [配置与来源 JSON](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/data/tau2-provenance.json)

五款航空客服中，持续动态相对原生的终局净变化在 −3 到 +3 题之间。严格对齐干预前状态后，只有极少数决策出现仅一方新增参考动作命中。这批单种子结果尚未显示动态检索能跨模型稳定改善下一步动作或终局成功率。

## 航空

τ²-bench v0.1.3 的航空题 0–49，每款客服模型在 Hermes Agent 0.23.5 上对每道题按五种策略各跑一次。顾客固定为 Qwen3.5-27B-Q4_K_M，实验种子 300，温度 0，上下文 65,536 tokens，单条回复上限 768 tokens。Qwen3.5-27B 是首批参考模型，随后四款使用同样的题目、技能、顾客模型与生成参数。跨模型比较复用了同一组 50 个任务。追加四款各有 2 题 × 5 臂冒烟，表中只计正式运行。[五臂策略定义](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/evaluation.md#τ²-多域五臂实验)

| 客服模型 | 原生 | 任务静态 | 单次动态 | 持续动态 | 动态＋信用 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-27B Q4_K_M | 31/50 | 36/50 | 33/50 | 34/50 | 32/50 |
| Qwen3.5-35B-A3B Q4_K_M | 35/50 | 33/50 | 32/50 | 34/50 | 36/50 |
| Qwen3.6-27B Q4_K_M | 34/50 | 33/50 | 32/50 | 31/50 | 31/50 |
| Qwen3.6-35B-A3B UD-Q4_K_M | 33/50 | 35/50 | 37/50 | 35/50 | 33/50 |
| Qwen3.8-27B UD-Q4_K_M | 27/50 | 26/50 | 30/50 | 28/50 | 25/50 |

持续动态对原生的同题净胜题数依次为 +3、−1、−3、+2、+1。Qwen3.8-27B 有 5 胜、41 平、4 负。该模型在干预前上下文相同的 53 次决策中，有 11 次改变工具或参数，只有原生一方独自新增一次参考动作命中。Qwen3.6-27B 的第 45 题呈现相反的局部变化：动态先查对订单，最终 DB 得 0；原生先问用户 ID，最终得 1。Qwen3.6-35B-A3B 第 44 题的持续动态与动态＋信用各记录一次客服 HTTP 错误，两臂均达到步数上限、官方得 0，评分器未返回分项，因此这两行的 DB 和 COMMUNICATE 留空。

下一步指标按每题 `reference_new / reference_eligible_decisions` 计算，再对两臂分母均大于零的 43 题等权平均。一次决策首次完整匹配尚未尝试的参考工具与参数才计作新命中。官方参考动作只覆盖可机械核对的部分动作；对话文本及替代方案的合理性需要结合轨迹判断。CSV 的 `reference_writes_succeeded` 另按整场统计有成功工具回执的参考写入项，每臂共有 55 项。

JSON 的 `airline.paired_dynamic` 保存每款模型的持续动态对原生、持续动态对任务静态两组结果。严格配对要求同题同轮的官方对话前缀、非系统出站消息、工具模式和规范化干预前系统提示相同，投递的技能正文不同。两臂对话一旦分叉，后续轮次通常无法如此配对。公开文件保存各模型严格配对的计数；仅凭逐场 CSV 无法从头重建历史逐轮配对。`strict_decisions` 为实际配对数，`strict_left_only_new` 和 `strict_right_only_new` 为仅一方新增参考命中的次数。`equal_task_next_reference_delta` 是两率之差，乘 100 后单位为百分点。

表中左臂均为持续动态。下一步差给出 43 题等权的首次命中率差，最后两列只统计干预前上下文能严格对齐的决策。同一模型多跑几轮或换种子后能否重复这些差异，有待验证。

| 客服模型 | 对照臂 | 终局胜/平/负 | 下一步差（百分点） | 严格配对决策 | 仅动态新命中 / 仅对照新命中 |
|---|---|---:|---:|---:|---:|
| Qwen3.5-27B | 原生 | 5/43/2 | +0.08 | 64 | 0/0 |
| Qwen3.5-27B | 任务静态 | 3/42/5 | −1.41 | 21 | 0/0 |
| Qwen3.5-35B-A3B | 原生 | 3/43/4 | +0.49 | 73 | 0/1 |
| Qwen3.5-35B-A3B | 任务静态 | 5/41/4 | +0.26 | 19 | 0/0 |
| Qwen3.6-27B | 原生 | 3/41/6 | +0.68 | 61 | 1/0 |
| Qwen3.6-27B | 任务静态 | 2/44/4 | −0.72 | 18 | 0/0 |
| Qwen3.6-35B-A3B | 原生 | 4/44/2 | −1.67 | 52 | 0/0 |
| Qwen3.6-35B-A3B | 任务静态 | 4/42/4 | −0.18 | 4 | 0/0 |
| Qwen3.8-27B | 原生 | 5/41/4 | +0.58 | 53 | 0/1 |
| Qwen3.8-27B | 任务静态 | 5/42/3 | −1.67 | 13 | 0/0 |

## 零售

首批双卡预注册实验用 Mistral Small 3.2 24B Instruct 2506 Q4_K_M 做客服，同一款 Qwen3.5-27B 做顾客。四道开发题 0、24、48、72 都在三臂下运行，种子 300。零售动态策略是在首次工具批次后顾客再次发言时选择一次技能。各题原生 / 静态 / 动态终局依次为 0/0/0、1/1/1、1/0/1、0/0/0，总计 2/4、1/4、2/4。动态对原生四题皆平，对静态 1 胜 3 平。

第 24 题有两项实际沟通检查；0、48、72 号题的清单为空，官方自动给 COMMUNICATE=1。三臂在首次机会各只有一个可判下一步动作，均合规。整场核验的四项必要写入中，原生成功 2 项、静态 0 项、动态 1 项。CSV 以空值标记零售协议未收集的航空局部指标。[恢复零售冻结包](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/tau2-retail-restore.md) · [零售配对与评分口径](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/evaluation.md#公开基准的成绩与分母)

## 从归档复核

在仓库根目录运行下列命令即可校验逐场成绩的字节并重算各臂终局，无需模型服务。

```sh
python3 - <<'PY'
import csv, hashlib, json
from collections import Counter
from pathlib import Path

data = Path("docs/data")
meta = json.loads((data / "tau2-provenance.json").read_text())
scores = data / meta["score_file"]
assert hashlib.sha256(scores.read_bytes()).hexdigest() == meta["score_file_sha256"]
with scores.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
keys = [(r["domain"], r["agent_model"], r["task_id"], r["arm"]) for r in rows]
assert len(rows) == len(set(keys)) == meta["number_of_cells"] == 1262
totals, successes = Counter(), Counter()
for row in rows:
    group = (row["domain"], row["agent_model"], row["arm"])
    totals[group] += 1
    successes[group] += int(row["official_reward"])
for group, count in sorted(totals.items()):
    print(*group, f"{successes[group]}/{count}")
PY
```

恢复原始运行目录后，可将 JSON 中的 `source_artifacts_sha256` 键解析为相对 `runs/SaSe/` 的路径以验证原件。航空 CSV 取自各场 `trials/task-<id>/<arm>/rescore.json`，与 `compare-report.json`、动作审计中的逐场得分及原复评文件哈希交叉核对。局部分子分母来自同批 `action-audit.json`。严格配对从各模型 `paired-next-step.json` 的共同前缀逐轮计数，核对 `summary.json` 中的统计。零售以独立的 `rescore.json` 为复评来源，同时核对逐场轨迹、投递回执和汇总。逐场重放官方评分需要原始轨迹、数据库和相同版本的评分器。对新跑完的航空实验，可以在仓库根目录用同一套口径重做动作审计与严格配对；将输出放到运行目录以外。

```sh
mkdir -p "$AUDIT_DIR"
python3 scripts/tau2_action_audit.py --run "$STUDY_DIR" --tau-root "$TAU_ROOT" --output-dir "$AUDIT_DIR"
python3 scripts/tau2_paired_next_step.py --run "$STUDY_DIR" --tau-root "$TAU_ROOT" --output-dir "$AUDIT_DIR"
```

## 分页与 AppWorld 的实证边界

- 分页的 24 道同题对照中，Mistral/Pi 加入真实页反馈后，首页动作从 16/24 提高到 24/24，修正动作的 8 题终局全部持平。另一组 18 道题只调整停止技能的末答格式，严格通过数在 Pi 上从 5/18 到 15/18，在 Hermes 上从 1/18 到 10/18。Pi 继续题则从 5/6 降到 4/6。[分页四臂结果](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/evaluation.md#分页四臂结果) · [留出集与停止格式](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/evaluation.md#留出集的位置与格式对照)
- Qwen/Pi 六题使用同一技能：追加用户消息时通过 2/6，临时系统消息时通过 6/6，原生也通过 6/6。宿主如何投递技能会影响观测结果。[宿主与投递位置](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/evaluation.md#留出集的位置与格式对照)
- AppWorld 的八道开发题在 Pi、Hermes 上形成 16 对。延迟到工具反馈状态变化再选技，修正调用技能投递从 2 次增至 8 次，两种策略的官方任务成功数均为 0/16。[AppWorld 对照](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/evaluation.md#公开基准的成绩与分母)


## 换服务器后的恢复顺序

**核对已有成绩**只需要 Git 和 Python 3。先取固定版本，再运行上文「从归档复核」中的命令。该命令校验 CSV 的 SHA-256 和 1,262 个唯一场次，输出 28 组终局计数。公开文件保留复评结果、指标分子分母和来源摘要。逐轮对话和 SQLite 仅留在原机；如日后删除，仍可复核这些汇总，但无法逐轮重放当时的官方评分。

```sh
git clone --depth 1 --branch archive-shichao-20261211 https://github.com/Shichaoxx/SaSe.git
cd SaSe
```

**重建实验环境**时，Shichao 的 Core 与 τ² 使用 Python 3.11.18，Hermes 单独使用 Python 3.14.10。Pi 测试使用 Node 22.23.5，`npm ci` 根据锁文件安装 Pi 1.6.0。AppWorld 实验使用 SDK 0.1.3.post1，数据按上游要求另行获取。τ²、Hermes 和 llama.cpp 应分别检出表中提交，llama.cpp 在目标机器上按其 CUDA 架构构建。四个 Python 环境的已装包版本可与新机逐项对照。[环境版本清单](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/data/experiment-environments.json)

| 用途 | 上游版本与提交 |
|---|---|
| τ² 任务与评分器 | [v0.1.3 · 5ba9e3e](https://github.com/sierra-research/tau2-bench/tree/5ba9e3e56db57c5e4114bf7f901291f09b2c5619) |
| Hermes 宿主 | [0.23.5 · a428f53](https://github.com/NousResearch/hermes-agent/tree/a428f5344f777ccafe389c79d5b09384abef1437) |
| llama.cpp 推理服务 | [b12823 · 3ab3851](https://github.com/ggml-org/llama.cpp/tree/3ab385146cad1a374dadc40e042dcc50edceb046) |

[GGUF 权重清单](https://github.com/Shichaoxx/SaSe/blob/archive-shichao-20261211/docs/data/gguf-weights.json) 记录 7 款模型共 8 个文件的固定仓库版本、相对路径、字节数与 SHA-256。按需要恢复的模型逐文件校验即可。Qwen4-35B-A3B UD-Q4_K_M 的两个分片均已校验，本轮成绩表中共五款航空客服模型，尚无 Qwen4 结果。

**验证新环境**时，在仓库根目录执行 `npm ci`。用 τ² 环境的 Python 运行 `make test`，并设置 `SASE_TAU2_TEST_ROOT`（τ² 源码）、`SASE_HERMES_PYTHON`（Hermes 解释器）和 `SASE_TAU2_LAUNCHER_DIR`（零售冻结启动器目录）以覆盖可选集成测试。把下列变量设为新服务器上相应路径，用只读检查先生成配置摘要。检查会读取模型文件并计算摘要，全程使用 CPU。

```sh
python3 scripts/tau2-multidomain.py --check --domain airline --tasks 0,1 \
  --gpus 2,3 --tau-root "$TAU_ROOT" --tau-python "$TAU_PYTHON" \
  --hermes-root "$HERMES_ROOT" --hermes-python "$HERMES_PYTHON" \
  --server "$LLAMA_SERVER" --user-weight "$USER_GGUF" \
  --user-alias qwen3.5-27b-q4_k_m --agent-weight "$AGENT_GGUF" \
  --agent-alias "$AGENT_ALIAS" --output "$SMOKE_DIR"
```

已有硬件守卫按物理编号核对 RTX 3090，GPU 2 为顾客、GPU 3 为客服，启动时核验各模型全层上卡。若新机卡型或编号不同，先适配并验证设备映射。设备一致时，用 `--run` 替换 `--check` 进行独立的两题五臂冒烟。正式实验用 `--tasks 0-49` 和新的输出目录，每个客服模型 250 场。相同参数与目录可断点续跑。原始运行目录齐全时，`--rescore` 还需要冻结清单中指定的评分器路径及环境。
