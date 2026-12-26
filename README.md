# 光学讨论班 · ⁸⁷Rb 中性原子分子基态仿真

平台7使用变分量子本征求解器（VQE）研究 H₂ 和 LiH。项目从光镊装载、原子搬运和原生门出发，模拟有限次数测量如何影响能量估计与制备态质量。全部结果来自数值仿真。

[科研报告](platform7/REPORT.md) · [硬件布局](platform7/hardware/layout.svg) · [预注册标准](platform7/management/ACCEPTANCE.md) · [AI 分工与审查](platform7/management/REVIEW_LOG.md) · [复现说明](platform7/README.md)

## 验收结果

目标为平均绝对能量误差 ≤ 1.6 mHa、平均物理保真度 ≥ 99%。不可恢复的失败计零。

| 分子与逐点数据 | 平均绝对误差 | 平均保真度 | 两项同时达标的点数 |
|---|---:|---:|---:|
| [H₂](platform7/experiments/H2/points.csv) | 0.717 mHa | 99.429% | 32/32 |
| [LiH](platform7/experiments/LiH/points.csv) | 2.479 mHa | 96.190% | 0/32 |

六比特 LiH 未通过正式验收。附加后处理把平均能量误差降至 0.101 mHa，但没有提高物理态保真度。

![两种分子的逐点误差与保真度](platform7/experiments/figures/accuracy.svg)

## 本地核验

在仓库根目录执行 `python3 check_results.py` 即可用标准库复算上表。该步骤只读取归档数据。

在 Linux 和 Python 3.12 下运行平台7测试

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r platform7/requirements.txt
source platform7/env.sh
python -m pytest -q platform7/tests
```

运行 `PYTHON="$PWD/.venv/bin/python" bash platform7/reproduce.sh` 重放主实验，耗时较长。

本课程版取自 a662aa4。platform5 和 platform6 仅保留物理模型、标定及相关输入。复现脚本省略旧平台独立回归，历史报告和日志保留原实验口径。
