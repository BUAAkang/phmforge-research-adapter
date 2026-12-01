# IBM PHMForge 99 题研究版

固定 IBM 数据提交 `7a7e8a5f140d89c562c0b2f870f500e259237b8e`。本版发布的是 2026-11-30 共享工具实验的题面、MCP 后端、工具参数和研究外评。99 题共用 36 种完整工具目录。98 题有可调用的 MCP，`bess_cost_001` 的全部输入在题面内。历史 75 题使用单独的 `phmforge-bench` 命令。[上游数据卡和各数据源条款](https://huggingface.co/datasets/ibm-research/PHMForge/blob/7a7e8a5f140d89c562c0b2f870f500e259237b8e/README.md)

## 安装与首次运行

推荐 Linux、Python 3.12。数值任务使用 CPU，本地模型和付费 API 都是可选项。

```bash
git clone https://github.com/zyqzyq007/phmforge-research-adapter.git
cd phmforge-research-adapter
git checkout v0.9.0
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu '.[ibm99]'
phmforge99 list
phmforge99 show bess_health_002
phmforge99 prepare bess_health_002 --episode runs/battery
phmforge99 check --episode runs/battery
phmforge99 call --episode runs/battery read_measurements \
  --arguments '{"battery_id":"B0005","start_cycle":0,"end_cycle":9}'
```

前十个实测放电循环的平均容量为 1.8354 Ah。本题和纯题面题 `bess_cost_001` 随 Git 发布，可以直接准备。每次新实验使用独立的 episode 目录，工具回执、训练状态和注册的预测制品写在该次目录。准备完成后请保持路径不变。要换位置时，在新路径再次运行 `prepare`。

## 完整输入与独立评测

| 材料 | 谁需要 | 内容 |
| --- | --- | --- |
| Git 源码 | 所有人 | 99 个研究题面、运行配方、冻结工具 schema、输入 SHA-256、评分算法和两个入门题 |
| `phmforge99-inputs-v0.9.0.zip` | 运行其余题的实验者 | 本版冻结的任务输入、训练及开发划分、任务所需的真实权重和发布方检查点 |
| `phmforge99-evaluator-v0.9.0.zip` | 独立运行评分的人 | 99 份与研究版评分器配套的逐题合同，包含外部参考结果 |
| 模型密钥及可选的私有 CA | 使用托管模型的人 | 私下由服务管理者签发，参见[模型接入](MODEL_API.md) |

完整包由维护者交付给有对应数据使用权限的合作者。为保留上游传感器数据的使用条件，GitHub 发布代码、来源和指纹。拿到包后直接传给 `--inputs` 或 `--evaluator`，无需解压，也无需早期 149 GB 历史环境。每个输入对象和评分合同在使用前均校验 SHA-256。`--download` 可选地获取清单中有明确上游 URL 的对象。预处理后的窗口、模型状态和派生输入仍需完整输入包。

```bash
phmforge99 prepare pdm_fault_009 --episode runs/bearing --inputs /path/to/phmforge99-inputs-v0.9.0.zip
phmforge99 check --episode runs/bearing --tools three
phmforge99 call --episode runs/bearing classify_bearing_envelope --arguments '{"split":"val"}'
```

| 数据族 | 输入及计算 |
| --- | --- |
| NASA PCoE 电池 | 指定循环截止点内的实际容量、电压等记录。部分题执行留出目标电池训练的 LSTM、微调 TTM 或预训练 Chronos 的真实前向 |
| NASA C-MAPSS FD001–004 | 发布方的发动机仿真轨迹，包含训练轨迹、开发设备划分和未标注测试前缀。涉及训练的 MCP 在任务内实际拟合 |
| EngineMTQA | 与发布方记录绑定的发动机信号和趋势前缀。两个合成题使用发布方端点。趋势风险档来自数据集注释 |
| 轴承、电机、齿轮和维护时间线 | 各题使用对应源的测量、批预测或事件行，包括 CWRU、HUST、Mendeley、MFPT、Paderborn、FEMTO、XJTU、IMS、GearboxUoC、ElectricMotorVibrations、RotorBrokenBar、PlanetaryPdM、Azure。类别覆盖及行级划分以题面为准 |

运行方能看到 `prompt.txt` 和本题工具。将评测包保存在外评账户或独立目录，限制 Agent 的文件系统和网络权限。MCP 的标签接口面向训练和验证集。已交付的测试预测使用独立评分器与标签配对。让有任意 shell 权限的 Agent 访问持有评测包的主机时，需要由运行者提供额外隔离。

## 连接 Agent 与评测

标准 MCP 客户端可将下列命令配置为 stdio 服务。该进程通过 stdin/stdout 收发 MCP 协议，将后端日志写到 episode 目录。

```bash
phmforge99 serve --episode /absolute/path/to/runs/bearing --tools three
```

`--tools original` 提供本项目的基础研究 MCP。`two` 在适用题增加工况寿命预测器和轴承包络谱分类器。`three` 进一步在趋势题增加跨传感器分类器。新增工具分别适用 6、2、10 题。每次启动时，现场注册的名称、说明、参数和顺序都会与对应实验的冻结目录核对。

仓库自带一个简洁的模型工具循环以便联调。历史论文比较使用各自的 harness；这里的 `run` 用于新运行。托管模型只接收题面、对话与工具回执。以下示例使用已配置的本地 SSH 转发或 HTTPS 地址。

```bash
phmforge99 run --episode runs/battery --tools three \
  --base-url "$PHMFORGE_BASE_URL" --model "$PHMFORGE_MODEL" \
  --key-file /private/inference.key --ca /private/ca.pem
phmforge99 score --episode runs/battery --answer runs/battery/answer.json \
  --evaluator /private/phmforge99-evaluator-v0.9.0.zip
```

评分器返回整题 `pass`、逐字段判定以及相应的任务指标。批预测须覆盖本题的全部测试 ID，引用制品必须绑定本次运行的输入和已注册句柄。将输入包和评测包放在不同位置可以独立交接运行与评分。

## 完整包校验

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `phmforge99-inputs-v0.9.0.zip` | 186831966 | `24839c31e8560612aca6130a504755dff720cd4e0a985e106c171ef69e150a40` |
| `phmforge99-evaluator-v0.9.0.zip` | 876940 | `ca43770f3f262c0411f76d2b3c4c5a925c7dd0c44d29e52e2a1341cfec867277` |

安装后可从源码检出目录运行全量环境核查。它会准备新目录，真正启动每题的 MCP 并逐项核对工具名称、参数和说明。耗时取决于 CPU、磁盘和并发数。运行只核对环境，没有模型调用和任务通过率。

```bash
python scripts/verify_ibm99.py --inputs /path/to/phmforge99-inputs-v0.9.0.zip \
  --output verification-runs/ibm99 --jobs 2
```
