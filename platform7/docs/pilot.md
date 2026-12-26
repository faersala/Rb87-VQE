# 求解器接口联调记录

这些是研发阶段的检查，沿用公开开发距离和相同种子。它们不独立，不进入正式计分，也没有做 FCI 或最终态保真度审查。

## 记录范围

早期联调时，物理后端曾返回混合的条件分布。首批检查以 compact 配置跑下列开发几何，临时程序把耗时、能量、原始能量、标准误、角度、预计时长、投影权重和制备开销打印到终端，未持久化逐次计数。随后拆分真齐备存活、制备损失和误启动分支。在当时的 fast 试跑中，LiH 1.60 Å 的能量约 −7.88015 Ha，理想诊断约 −7.88107 Ha，真齐备且制备存活的样本约占 97%。该条也是近似工作记录，缺少原始计数和完整的中间硬件版本。早期联调结果无法逐位重放，不据此作统计推断。

[pilot.jsonl.gz](pilot.jsonl.gz) 用冻结求解器和分支抽样接口重建前述 compact 检查，共 27 行，另附 1 行 fast 命令行实际调用记录。算法、物理及测试源码对应 480947f。旧版本的能量与重建的均值允许不同。每行独立 JSON，含硬件参数和完整的 result.history。前 27 行的 wall_s 是该次 solve 的仿真壁钟秒数，包含首次调用的缓存初始化，不含 build 或输出写盘。末行直接保留命令行 JSON 模式，无 wall_s。

## 重建方法

在仓库根目录执行。先创建一个尚不存在的输出文件以供复查。

~~~sh
source platform7/env.sh
.venv/bin/python -m platform7.vqe LiH 1.60 --output /tmp/solver7-example.json
.venv/bin/python - <<'PY'
import gzip, json, time
from platform7 import chemistry, physics, vqe
with gzip.open("/tmp/solver7-replay.jsonl.gz","xt") as out:
    for molecule,distances in (("H2",[.45,.74,1.4,2.6]),("LiH",[1.1,1.6,2.4,3.3,4.2])):
        for distance in distances:
            h = chemistry.build(molecule,distance,orbitals="mp2")
            hw = physics.build(h.nqubits,"compact")
            for options in [dict(ideal=True,exact=True),dict(ideal=True),{}]:
                start = time.perf_counter()
                result = vqe.solve(h,hw,71031,**options)
                record = dict(molecule=molecule,distance=distance,seed=71031,
                              options=options,hardware=hw,result=result,
                              wall_s=time.perf_counter()-start)
                print(json.dumps(record,allow_nan=False),file=out)
    with open("/tmp/solver7-example.json") as sample:
        print(json.dumps(json.load(sample),allow_nan=False),file=out)
PY
~~~

默认 pair、detect、三轮 rotosolve。每个有限采样求解均提交 600,000 个训练请求和 1,000,000 个独立复测请求。理想解析只作算法诊断，不计为物理运行。以下是重建的总能量，单位 Ha。最后一列为 compact 物理模拟复测在最终参数固定条件下的标准误，单位 mHa。

| 分子 | Å | 理想解析 | 理想有限采样 | 带噪 detect | 标准误 |
|---|---:|---:|---:|---:|---:|
| H2 | 0.45 | -0.99841501 | -0.99917168 | -0.99891074 | 0.408 |
| H2 | 0.74 | -1.13728339 | -1.13738265 | -1.13600347 | 0.434 |
| H2 | 1.40 | -1.01546810 | -1.01551815 | -1.01376363 | 0.443 |
| H2 | 2.60 | -0.93519571 | -0.93512458 | -0.93240178 | 0.253 |
| LiH | 1.10 | -7.82359860 | -7.82320688 | -7.82122703 | 0.329 |
| LiH | 1.60 | -7.88107199 | -7.88083610 | -7.87751226 | 0.339 |
| LiH | 2.40 | -7.82993667 | -7.82997313 | -7.82782511 | 0.354 |
| LiH | 3.30 | -7.79077381 | -7.79101915 | -7.78659256 | 0.295 |
| LiH | 4.20 | -7.78323760 | -7.78315904 | -7.77825658 | 0.264 |

fast 命令行样例输出为 −7.88096450 Ha，标准误 0.325 mHa。相同末态的全哈密顿量裸估计为 −7.85898714 Ha，读出逆变换估计为 −7.87187740 Ha。全哈密顿量复测用 200,000 个请求，投影复测用 800,000 个请求。投影全 Z 组有 319,991 条记录，其中 16,162 条不满足配对约束；逆响应后的投影权重为 0.98466。全程 2,220,899 次装载，1,600,000 次放行，1,594,326 次真齐备放行。包含回波、相位闭合和测量基变换在内的单比特门 160,846,682 个，CZ 9,600,000 个，预计硬件总时间 1,722,576.5 秒。控制器放行、制备存活和投影权重均不等于真实基态保真度。
