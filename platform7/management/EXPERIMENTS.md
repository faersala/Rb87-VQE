# 数据和重放说明

从仓库根目录执行 [README](../README.md) 中的一键命令。完整参数在 [脚本](../reproduce.sh) 内，版本见 [requirements.txt](../requirements.txt)。下列路径相对于 [experiments](../experiments)。

| 目录或文件 | 内容 |
|---|---|
| pilot-H2、docs/pilot.md（后者在 platform7 下） | 开发接口变更前后的同种子复核、历史联调说明。主试验以最终接口为准 |
| search-H2、search-LiH | 10×4 与 12×5 个开发请求，再用独立随机流验证 4、5 个请求。development.json、ranking.json、winner.json、validation.json 及逐次压缩原始数据 |
| H2、LiH | lock.json 包含锁定提交、源码摘要、候选、独立系统熵、网格及种子。raw/00…31.json.gz 为各几何原始数据，points.json 和 CSV 为评分，summary.json 为整条曲线。secondary.json 为同批计数的附加估计 |
| controls-H2、controls-LiH | 逐个请求的原始记录，index.json 的 id 对应三位编号。controls.json 合并两表共 290 行。tag 为方案，curve_analytic 与 curve_finite 为正式核间距的事后理想对照。其他使用开发几何。chosen 和某些等价基线采用相同种子，不当独立重复 |
| short | 10 分钟、1 小时、24 小时另设最少分组覆盖，三档各五个配对随机流，分别训练 detect 与 distill。每条记录独立计费 |
| basis.json、scale.json | 原子轨道积分重建与基组、冻结核、活性空间对照，离线容量界。见 verification/basis.py 和 scale.py |
| bounds.json、vendor.json | 原生 CZ 积分、调度上界、按几何的采样外推、误差分解，厂商文件 URL 与校验摘要 |
| figures | 势能、精度、所有优化评估和限时结果 SVG |

## 从一个文件追到分母

~~~bash
gzip -cd platform7/experiments/LiH/raw/30.json.gz | python -m json.tool | less
~~~

result.history 每条记录的 requested 是各基提交量，load_bins 的前 16 桶为首次宣告在第几次装载，最后一桶为未宣告。counts 每行是按整数低位在前解释的相机位串次数，行和等于提交数减去超时。ready_by_group 和 good_by_group 是离线可查的隐藏分支数。最后一条 remeasure 先记录独立全哈密顿量直方图，随后为检测组。控制器更新只读取可观测的能量和矩。每次调用的 prep 与 basis_costs 记录资源单价，seconds 为该调用的串行耗时。完整请求顶层再加 controller_s。

points 中 energy、fci、hf、se、core、nuclear 以 Ha 计，abs_mha 是绝对误差。noisy_at_theta 为真启动且存活的完整物理态期望，infinite_at_theta 为给定参数的相机分布经主估计式求出的极限。两者仅在离线评分使用。full_groups 和 final_terms 按未约化自旋轨道，measured_terms 和 final_full_groups 按实际编码，final_groups 还含独立投影组。prep_single、prep_cz 和 prep_depth 按单次制备计。single、cz、depth 按整个请求累计。云端 setup_s 计建模与构型初始化，cloud_s 计求解，audit_s 单列。
