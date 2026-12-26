# 平台 7　⁸⁷Rb 分子 VQE

**[中文科研报告](REPORT.md)** · [预注册](management/ACCEPTANCE.md) · [审查和返工](management/REVIEW_LOG.md) · [数据目录](management/EXPERIMENTS.md) · [六位硬件图](hardware/layout.svg)

H₂ 验证通过。LiH 六比特正式验收未通过。主结果为 32 点等权平均绝对误差 2.479 mHa，平均物理保真度 96.19%，联合通过 0/32。附加能量后处理降至 0.101 mHa，保真度不变。所有数字均为有效物理模型的仿真。

![曲线和目标](experiments/figures/accuracy.svg)

## 一键重放

在仓库根目录使用 Linux、Bash 和 Python 3.12（含 venv）。第一次运行从 Python 包索引安装固定版本。已验证 Python 3.12.14、x86_64、单线程 BLAS。所有输出写入独立的 platform7/outputs 时间戳目录，已有归档不动。

~~~bash
./platform7/reproduce.sh
~~~

默认重放硬件校准、平台 7 测试、32+32 点全部训练与复测、附加估计、短时对照和独立审计，绘图时从归档读取开发对照。在此基础上加跑开发搜索、时间研究、理想曲线、8 比特扩展、基组和 10 比特容量对照可运行

~~~bash
FULL=1 ./platform7/reproduce.sh
~~~

若已安装 [固定依赖](requirements.txt)，可设 PYTHON=.venv/bin/python 跳过环境创建和安装。脚本允许传入一个尚不存在的目录作为唯一参数。复核要求除云端计时外的所有 JSON 字段完全一致，硬件与图表实施文件比对。CPU、BLAS、依赖或浮点环境变化可能导致最后几位不同，甚至影响优化器的离散决策。发生差异请保留两边数据检查，勿重抽种子。首轮开发联调记录和外部厂商网页快照不属于可重放的正式实验。

## 单独求解

~~~bash
source platform7/env.sh
platform7/.venv/bin/python -m platform7.vqe LiH 1.60 --profile fast --seed 71031 --output platform7/outputs/lih-example.json
~~~

这个入口做独立的全占据编码、MP2 虚轨道初值演示，不会读入 FCI 或打分。输出文件须为新路径。正式流程使用各自 lock.json 的配置，H₂ 使用 pair2，LiH 使用 canonical 和可优化轨道。复查所有正式计数可运行

~~~bash
source platform7/env.sh
platform7/.venv/bin/python -m platform7.verification.audit platform7/experiments/H2 platform7/experiments/LiH
~~~

## 阅读路径

- [化学积分与映射](docs/chemistry.md) → [变分电路与估计器](docs/vqe.md) → [原子、通道和商用器件](docs/hardware.md) → [相关研究](docs/related.md)
- [H₂ 逐点 CSV](experiments/H2/points.csv) · [LiH 逐点 CSV](experiments/LiH/points.csv) · [LiH 原始直方图](experiments/LiH/raw) · [条件上界与误差分解](experiments/bounds.json)
- [任务书](management/REQUIREMENTS.md) · [进度](management/PROGRESS.md) · [未解决问题](management/UNRESOLVED.md) · [下一轮入口](management/NEXT_TASK.md)
