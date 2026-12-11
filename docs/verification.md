# Observe & Recall 验证报告

本报告覆盖 Pi 1.6.0 的 `openai-completions` 接口和 Hermes Agent 0.23.5 的 `chat_completions` 中间件。测试通过真实宿主加载插件并执行工具循环。回环地址上的确定性 provider 返回工具调用，并在接收端核对技能补丁。技能对模型任务成功率的影响另用同题配对评估测量。

## 真实模型对照

将支持工具调用的本地 OpenAI-compatible 服务绑定在回环地址。在 `sase-dev` 中设置 `SASE_PYTHON` 为当前 Python，使用 `SASE_COMPARE_MODEL` 指定模型，使用 `SASE_COMPARE_PROVIDER` 指定服务的 `/v1/chat/completions` 地址。执行 `node scripts/compare-recall.mjs <新的运行目录>`。

三组分别禁用扩展、在工具反馈后固定提示、按状态召回。每类分页场景用五个固定样例，三组共 45 次运行。判分核对实际翻过的页与终局返回的记录 ID。账本在本地临时盘写入，运行结束后把一致的 SQLite 快照和样例、调用证据、模型设置、源文件哈希及指标归档到运行目录。对照结果只覆盖本次指定模型和分页任务。

## 复现

在仓库根目录安装锁定依赖，然后运行验收与性能测试。依赖就绪后，所有测试都使用本地资源。故障测试依赖 POSIX 进程信号。

```sh
npm ci
make test
make bench
```

`make test` 运行 Python 核心与协议测试、Node.js 适配器测试和下表的 Pi 集成场景。要检查从分页事件到 provider 回执的完整记录，单独执行以下命令。演示结束时会打印账本的查询命令。

```sh
npm run demo -- --case=all-more --keep-evidence
```

### 多宿主共存

将 `SASE_HERMES_PYTHON` 指向装有 Hermes Agent 0.23.5 的解释器，再执行 `make test`，会启用真实的 Hermes 集成测试。该用例先让真实 Pi 在临时工作区产生决策与回执，再让 Hermes 用相同工作区与 SQLite 运行三道分页题。测试比对 Pi 的原记录，并从 `doctor.recorded_hosts` 核对两种宿主的版本。[测试入口](../tests/test_hermes_host.py)

Hermes 的三个场景依次产生 3、2、2 次 HTTP 请求。继续翻页的场景在第二次请求携带一份技能提示，其余请求均无提示。测试分别检查模型接收的请求、Core 中的 `context` 与 `request_payload` 回执，以及 Hermes 返回的会话消息。这个用例在临时 profile 中关闭原生记忆并只启用分页工具。启用宿主记忆后的行为另按跨宿主实验协议验证。[宿主适配协议](protocol.md#多-agent-插件)

### 系统消息投递

运行 `20261202-pagination-role-audit/plugin-live` 使用 Qwen3.5-27B Q4_K_M、单槽 65,536 上下文、任务种子 `120248`。Pi 1.6.0 和 Hermes 0.23.5 均通过实际插件入口，各做一道应停止、一道应继续的题。四题的下一步动作和严格终局均正确。独立回环接收端逐字节转发请求，10 次均收到 HTTP 200；四份技能仅在各自第 2 次请求的首条系统消息中完整出现。两道继续题的第 3 次请求均已移除技能。每次都核对了批准版本、决策 ID 与完整补丁的 SHA-256。[被动转发与核验脚本](../scripts/verify-pagination-placement.py) · [运行方式](../README.md#接入-hermes-agent)

默认的 `user` 模式与显式的 `system` 模式分别测试。Pi 测试覆盖伪造技能头、缺少有效系统消息、重试与下一次调用；Hermes 同时核对中间件执行后实际可见的消息。四次实机运行验证了插件投递及生命周期。比较两种位置对模型成绩的影响另有同题三组试验。[Pi 边界测试](../plugins/pi/boundaries.test.mjs) · [Hermes 宿主测试](../tests/test_hermes_eval.py) · [留出集位置对照](evaluation.md#留出集的位置与格式对照)

## 功能与故障验证

测试覆盖三个不同的目标与反馈组合。获取全部数据且仍有下一页时注入 `paginate`。将反馈改为末页，或将目标改为只取第一页，均会跳过。每种情况都核对状态快照、源事件引用、技能版本和决策理由。

| 场景 | HTTP 请求 | 含冻结补丁的请求 | 验证结果 |
| --- | ---: | ---: | --- |
| 获取全部，有下一页，Pi 重建上下文 | 4 | 2 | 同一逻辑调用只分配一次。503 响应前后的两次请求各含一份相同补丁 |
| 获取全部，已到末页 | 2 | 0 | 决策理由为 `last_page` |
| 只取首页，仍有下一页 | 2 | 0 | 决策理由为 `first_page_only` |
| 获取全部，有下一页，HTTP 客户端重试 | 4 | 2 | 关闭宿主级重试后，客户端两次发送相同的冻结补丁 |
| 禁用扩展 | 3 | 0 | Pi 完成分页任务，账本中没有决策 |
| 终止已响应的 Core 进程 | 3 | 0 | Pi 完成分页任务并报告降级，账本中没有虚假的投递回执 |
| 暂停 Core 触发超时，然后恢复 | 3 | 0 | Pi 完成分页任务，迟到响应未进入后续请求 |

表中的 HTTP 请求数包含初始模型调用及所有重试。脚本逐次核对页面序列和终局文本，并分别记录近端与远端结果。七个场景中与预期序列无关的模型调用数为零，Pi 在禁用扩展、进程终止和超时测试中均完成任务。测试还检查了 Pi 会话文件中没有补丁标记、SaSe 数据库中没有合成工具行的内容标记。[集成测试与 provider](../scripts/pi-demo.mjs)

运行 `all-more` 时，测试调用 `pi install --local` 注册扩展，由真实 Pi 从项目设置加载。配套测试验证项目级卸载、分支隔离、同一次调用重复构建上下文、并行工具结果归属、事件重放、决策落库后的进程恢复，以及 IPC 超时后的响应配对。[核心与安装测试](../tests/) · [Pi 适配器与边界测试](../plugins/pi/)

## 决策延迟

参考测量的运行环境为 macOS、Python 3.12.13、SQLite 3.51.2 和 Node.js 26.0.0。基准复用 Pi 插件的 IPC 客户端，对常驻 Core 和新的 SQLite 账本逐次发送 `decide`。每个场景预热 10 次，随后测量 100 个不同逻辑调用。P95 为升序样本的第 95 个值。计时包含序列化、IPC、投影、技能选择及 SQLite 提交，止于客户端收到决策。[基准程序](../scripts/benchmark.mjs)

| 场景 | 热态 P95 |
| --- | ---: |
| 获取全部，有下一页 | 0.303 ms |
| 获取全部，已到末页 | 0.320 ms |
| 只取首页，仍有下一页 | 0.310 ms |

同次运行从启动子进程到第一次 `inspect` 响应耗时 **60.951 ms**，其中包含新数据库初始化。三组热态 P95 均低于 100 ms 的基准目标。Pi 适配器的默认同步请求截止时间为 200 ms，可通过 `SASE_TIMEOUT_MS` 设置。不同并发度、存储条件与宿主版本需分别测量。

## 软件与许可

| 组件 | 来源与许可 |
| --- | --- |
| SaSe Core、Pi 适配器、分页工具和测试 provider | 源码与测试随项目发布。[MIT 许可证](../LICENSE) |
| Pi 及 Node.js 依赖 | Pi 版本固定为 `@earendil-works/pi-coding-agent@1.6.0`，许可为 MIT。锁文件包含 123 个依赖条目，各条目给出版本、完整性校验和许可标识。[npm 锁文件](../package-lock.json) |
| Python 运行与构建 | 运行时使用 CPython 标准库及 SQLite。CPython 使用 Python Software Foundation License，SQLite 为 public domain。构建后端为 setuptools（MIT）。[打包配置](../pyproject.toml) |
