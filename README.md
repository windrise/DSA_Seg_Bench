# DSA Seg Bench

DSA 冠脉造影序列的血管增强、中心线提取和分支连接复核。项目保留历次算法，便于对照原图检查断支、投影交叉与误连接。

## 运行基础流程

在项目根目录使用 Python 3.12。将灰度 PNG 按帧顺序放在单独的目录中。也可使用内含 `frames/*.png` 的 ZIP，避免混入标注和渲染结果。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run_pipeline.py --input /path/to/frames --output-dir outputs
```

合成测试不需要病例数据，覆盖双时窗门槛、亚像素定位、错误方向拒绝和候选路径隔离。基础入口生成增强与置信度结果。后面的单序列复核依赖额外的本地输入。

## 版本与数据边界

| 目录 | 作用 |
| --- | --- |
| v3、v4 | 跨帧融合、中心线成树与残差细支补回 |
| v5、v51 | 连接候选比较、伪影排查与细支回归 |
| v6_time | 双向运动估计、逐帧证据与质控 |
| v7_local | 保存观测森林，另存单树假设 |
| v8_refine | 复核 B70 上游与 B54 接点，单独保存候选和亚像素折线 |

V3 至 V8 是特定序列的研究代码。分支编号、帧号、视野与门槛依赖该序列。上游阶段的运行顺序为 `v3/run_v3.py`、`v4/run_v4.py`、`v51/run_v51.py`、`v6_time/run_v6.py`、`v7_local/run_v7.py`。V5 是历史对照。

本地配置默认为 `private/case.json`，可用 `DSA_CASE` 指向其他私有路径。配置按阶段提供原始输入 input、回归参考 anchors、tips、ends、tracks、局部复核视野与版本校验值 frames_sha256、v6_signature。DSA_INPUT 可覆盖输入路径。复现同一结果需要对应序列、配置与基线输出。公开仓库不包含这些私有数据。运行生成的 HTML 内嵌原图，请只在获授权的环境中查看。

## V8 接点复核

已有本地 V5.1 与 V7 观测结果时，运行以下命令。

```bash
python3 v8_refine/run_v8.py
```

脚本从 `outputs_v7/observed` 读取基线并重算运动。以 0 起算的第 52 帧提出候选，在第 49–51、53–55 帧和第 32–42 帧两个时窗内独立统计支持度。坐标为 (x, y)，像素原点在左上。V8 对照图和审计结果写入 `outputs_v8`，重复运行添加时间后缀。

- `observed/` 是正式输出。以 edges_table.csv 的父子关系判断连接。整数像素相邻或投影交叉均不能单独证明相连。精修后的浮点折线在 subpixel_v8.json 中。
- `candidate_only/` 用于检查 B70 的两点延伸。该层和正式层均保留开放接点，不作为已接通的单树导出。
- `B70.json` 记录等管壁距离的对照、平移敏感性与旁路搜索。`B54.json` 分开记录出段和接缝表现。
- `candidate_links.json` 记录尚未认定的父支。`audit.json` 核查拓扑、逐条补回分支和独立参考轨迹。检测到丢失、错误连接或数据版本不符时停止发布。

这些检查用于单序列算法调试。时窗与参数复核不能替代人工标注或跨病例评估，结果仅供研究。

## 固定配准的交叉复核

完成 V8 后，可运行 `python3 v8_refine/crosscheck.py > outputs_v8/crosscheck.json`。此命令只读原序列和两版结果，不会改动分支。对 B54 分别调整切向估计所用的上下文和评分点数，同时检查接缝两端是否在同一帧都有正对比。对 B70 保持帧、中心与运动场一致，比较竖直、首尾连线的法线和等壁距采样，并记录侧翼接近或进入主干的次数。统计单位是采样点和视频帧，不能当作独立病例。
