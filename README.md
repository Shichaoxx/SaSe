# SaSe · State-aware Skill Evolution

SaSe 通过宿主插件为 agent 提供状态感知的技能检索。每次模型调用前，它把**用户要完成的目标**和**工具刚刚返回的事实**放在一起，决定是否给模型一条已批准的技能提示。宿主负责模型调用和工具执行，SaSe Core 把每次决定及其依据保存在本地 SQLite 中。

## 研究目标

什么状态足以决定下一步需要的帮助？在相同机会和预算下，按状态选择技能能否优于固定提供技能？一次提示改变了下一步行动，又对最终任务结果贡献了多少？SaSe 用同题对照研究这三个问题。分页是第一个可逐步核对的任务。日常插件按状态决定是否提供已批准的分页技能。多技能实验在同一审批库中选择继续或停止，将下一步动作与终局评分关联到同一机会。AppWorld 实验另设三种通用 API 操作技能，用官方世界状态评分。[实验设计](docs/evaluation.md#研究验证顺序)

验证使用本地 Qwen3.5-27B 与 Mistral Small 3.2 24B 的 Q4_K_M 权重。Pi 与 Hermes 是首批适配的宿主，共用状态、技能审批和证据协议。两者已有请求级投递与工具调用验收。开启宿主原生记忆后的跨会话效果仍待测量。[宿主适配与验收](docs/protocol.md#多-agent-插件)

## 实验发现

- **状态可以纠正下一步动作。** 在同一批 24 道分页题上，Mistral/Pi 的首页动作正确数从只看目标时的 16 提高到同时看目标和页反馈时的 24。动作由错转对的 8 题严格终局全部持平。动态组读对了所有页，只有 6 题按要求交付了严格 JSON。[分页同题结果](docs/evaluation.md#分页四臂结果)
- **提示放在哪里、何时交付格式要求，都值得单独验证。** Qwen/Pi 的 6 道留出题中，无投递和临时系统消息各通过 6 题，追加用户消息通过 2 题。Mistral 只在停止技能中重申格式后，两宿主的停止题成绩都提高，Pi 的继续题仍出现两次严格终局退步。[位置与技能正文](docs/evaluation.md#留出集的位置与格式对照)
- **换到了不同的技能，任务仍可能失败。** 在 AppWorld 的 8 道 dev 任务上，延迟到状态变化再选技，使 Mistral 的修正调用技能投递从 2 次增至 8 次。两个宿主上的 16 对比较中，两个策略均无官方整题通过。[公开基准的成绩与分母](docs/evaluation.md#公开基准的成绩与分母)

## 从一个分页任务看决策

工具返回“还有下一页”时，要不要继续取数，取决于用户要几页。仓库自带的分页工具和 `paginate` 技能可以重现三种结果。

| 任务目标 | 当前页反馈 | SaSe 决策 |
| --- | --- | --- |
| 获取全部记录 | 有下一页 | 注入分页技能，提示按游标继续读取 |
| 获取全部记录 | 已到末页 | 跳过，读取范围已覆盖 |
| 只获取第一页 | 有下一页 | 跳过，已达到用户指定的范围 |

![Pi 将目标和工具反馈交给本地核心，核心按状态匹配已批准的技能，返回注入或跳过，并记录决策和实际曝光证据。](docs/architecture.svg)

**同一次逻辑调用只分配一次。** Pi 重试时复用相同的决策和技能版本。账本分别记录插件修改了哪次调用的上下文，以及在哪个观察位置发现了完整提示。演示还会在独立的 HTTP 接收端检查每次请求实际携带的内容。

## 运行本地演示

在仓库根目录执行。需要 Python 3.10+、Node.js 22.19+ 和 npm。演示使用真实的 Pi 1.6.0 工具循环和本地脚本化模型服务，无需 API 密钥。

```sh
npm ci
npm run demo -- --case=all-more --keep-evidence
```

演示会让一次模型请求收到 503，然后验证重试前后的两个请求各携带一份相同的提示。最后一行给出可直接运行的 `inspect` 命令，用它查看本次运行的目标、页状态、技能内容哈希和回执。运行 `make test` 可复现三个决策场景、重试及故障测试。运行 `make bench` 可单独测量从 Pi 客户端发起决策到收到 SQLite 提交结果的延迟。

## 接入自己的 Pi 项目

在已执行 `npm ci` 的 SaSe 仓库中安装 Python 核心，再切换到要启用扩展的项目。项目级安装与技能审批相互独立。

```sh
SASE_REPO="$(pwd -P)"
python3 -m venv .venv
.venv/bin/python -m pip install -e .
export SASE_PYTHON="$SASE_REPO/.venv/bin/python"
PI_BIN="$SASE_REPO/node_modules/.bin/pi"

cd /path/to/your/project
"$PI_BIN" install "$SASE_REPO/plugins/pi" --local --approve
"$SASE_PYTHON" -m sase import "$SASE_REPO/examples/paginate/SKILL.md"
```

审阅该技能后，将以下占位符换成导入时返回的 `skill_version`。批准记录与当前项目绑定。

```sh
"$SASE_PYTHON" -m sase approve 'paginate@<完整内容哈希>'
"$PI_BIN" --approve
```

任务首行写入 `sase.goal=all` 或 `sase.goal=first`，下一行写任务正文。宿主提供名为 `sase_page` 的工具，并在返回值的 `details.has_next` 中给出布尔值。可以直接参考[演示工具实现](scripts/pi-demo-tool.ts)。

扩展在 Pi 会话中复用一个 Python 子进程，同步决策默认最多等待 200 ms。超时或核心退出后，Pi 继续原生执行。使用 `SASE_TIMEOUT_MS` 调整等待时间，使用 `SASE_DB` 覆盖默认数据库 `~/.sase/sase.sqlite3`。SaSe 持久化目标枚举、分页标志、技能版本和证据标识。原始工具行、游标和模型请求正文留在宿主侧。

在目标项目中可检查环境和最近的能力记录，或移除扩展。

```sh
"$SASE_PYTHON" -m sase doctor
"$PI_BIN" remove "$SASE_REPO/plugins/pi" --local --approve
```

## 接入 Hermes Agent

Hermes 插件位于 `plugins/hermes/`。将该目录放入所选 Hermes profile 的 `plugins/sase/`，在该 profile 的 `config.yaml` 的 `plugins.enabled` 列表中加入 `sase`。Hermes 的 Python 环境需要能导入本仓库的 `sase` 包。用 `SASE_DB` 和 `SASE_WORKSPACE` 指定技能库和当前项目，并在该工作区导入和批准技能。任务首行和 Pi 一样接受 `sase.goal=all` 或 `sase.goal=first`。

Hermes 适配器在 `chat_completions` 请求边界关联 `sase_page` 的工具调用与返回 JSON 中的布尔字段 `has_next`。补丁只进入本次模型请求的消息副本。两个宿主均可使用同一份已批准技能。每个宿主的回执注明实际观察位置。[Hermes 插件](plugins/hermes/) · [适配协议与能力检查](docs/protocol.md#多-agent-插件)

Pi 1.6.0 和 Hermes Agent 0.23.5 也支持将本次 Core 选中的完整技能临时附加到系统提示。启动对应宿主前设置：

```sh
export SASE_INJECTION_PLACEMENT=system
```

默认值 `user` 保留原有用户消息投递。系统模式仅在 Pi 的 `openai-completions` 或 Hermes 的 `chat_completions` 请求含唯一首条纯文本 system 消息时生效。格式不符时插件记录诊断，并让宿主按原请求继续。技能来自当前工作区批准的版本，工具输出和用户输入只影响状态判定。插件将本次决定的完整补丁附加到请求副本，同一逻辑调用重试时可再次投递，下一逻辑调用重新决策。它不会把技能写入会话历史或宿主记忆。

使用 `sase inspect` 可看到系统模式回执中的 `role` 与 `patch_sha256`。该摘要覆盖 Core 的决定标记和全部技能正文。Pi 在 `before_provider_request` 记录本插件返回给宿主的请求；若另有后续扩展重写请求，以独立接收端为准。Hermes 在 `pre_api_request` 核验所有请求中间件处理后的角色与正文。评测 JSON 可显式指定 `"injectionPlacement": "system"`。已配置本地模型与两种宿主时，可复验实际出站请求：

```sh
SASE_HERMES_PYTHON=/path/to/hermes-python python scripts/verify-pagination-placement.py \
  --service /path/to/ready.json --output /path/to/new-results
```

用装有 Hermes Agent 0.23.5 的 Python 可运行独立的宿主验收。测试会创建临时 profile，注册合成分页工具，并启动回环模型服务。

```sh
SASE_HERMES_PYTHON=/path/to/hermes/bin/python \
  python3 -m unittest discover -s tests -p test_hermes_host.py -v
```

接入真实的本地 llama.cpp 服务时，Hermes 0.23.5 会在启动 Agent 时检查服务端实际提供的上下文窗口，最低为 64,000 tokens。用 Qwen3.5-27B `Q4_K_M` 和 4,096 tokens 窗口验证时，宿主在首次模型请求前退出。继续翻页、末页停止、仅取首页三题均未评分，账本中有 0 条决策和 0 条曝光回执。[Hermes 0.23.5 的窗口检查](https://github.com/NousResearch/hermes-agent/blob/a428f5344f777ccafe389c79d5b09384abef1437/agent/agent_init.py#L1891-L1929)

同一份权重在单槽 65,536 tokens 下完成了这三题，页序列分别为 `[1,2]`、`[1]`、`[1]`，最终 ID 均正确。7 次模型调用中，只有需要继续翻页的那次在请求侧观察到技能提示。这三题用于验证宿主集成。已有模型服务时，指定它实际使用的别名和回环地址，以下命令会在新目录保存逐题结果和 SQLite 账本。

```sh
PYTHONPATH=. SASE_HERMES_PYTHON=/path/to/hermes/bin/python \
  python3 tests/test_hermes_host.py --live --base-url http://127.0.0.1:8080/v1 \
    --model qwen3.5-27b-q4_k_m --output /path/to/new-hermes-run
```

## 协议与验证

- [实验与服务器迁移归档](docs/tau2-results.md) 汇总五款航空客服模型和零售对照的正式成绩，附逐场数据、权重校验清单与换机复现步骤。
- [Core 协议](docs/protocol.md) 定义状态快照、版本冻结、重试语义和账本字段。
- [分页配对评估](docs/evaluation.md) 给出 Native、Fixed 和 Gated 三组的运行命令与评分口径。[调用预算试验](docs/bounded-pagination.md) 对照两个技能版本，分别报告严格成功率、工具成本和最终答案中的记录覆盖。
- [多技能同题对照与公开基准](docs/evaluation.md#多技能和公开任务的同题对照) 说明 Pi、Hermes 共用的任务清单、AppWorld 官方评分和 τ²-bench 零售对话。
- [本地 Qwen3.8-27B 实验](docs/local-27b-pagination.md) 先校准模型原生的取数与停止行为，再用独立任务比较三种策略。
- [验证记录](docs/verification.md) 列出 Pi 及 provider 的实测范围、故障行为和延迟测量方法。
- 项目采用 [MIT 许可证](LICENSE)。
