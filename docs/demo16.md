# Demo16 实时降落计分

Demo16 从固定机位的 RTSP 视频流识别滑翔伞降落。默认用 Demo17 的姿态跟踪确认降落，随后在独立进程里用 Demo15 的 `fusion` 模型精修该运动员的落点和成绩。默认地址为 `rtsp://117.141.22.232:8554/live/spl-h265`。

## 安装与运行

使用项目已有的 `.venv-demo15`、`yolo11n-pose.pt` 和 Demo15 模型权重。PATH 中需要带 `libx264` 编码器的 FFmpeg 和 ffprobe。以下安装命令会补齐 Excel 和终端进度条所需的依赖。

```bash
.venv-demo15/bin/python -m pip install -r requirements-demo16.txt
python3 16_demo_RTSP实时降落计分.py
```

中文入口的 `读取范围秒数 = 300` 从首个可完整解码的关键帧起累计接收 300 秒视频，然后处理队列并退出。尾段按帧时间戳截取。修改为其他正整数可缩短调试，修改为 `False` 可持续运行。断流和重连期间的等待不计入视频时长。程序持续将收到的画面写入本地，推理处理时间取决于设备和候选人数。

```bash
# 指定读取时长、设备和一个新输出目录
.venv-demo15/bin/python scripts/run_demo16.py --stream-duration 30 --device cpu --output output/demo16_test

# 持续运行，按 Ctrl+C 停止拉流并处理已接收的画面
.venv-demo15/bin/python scripts/run_demo16.py --stream-duration false
```

`--rtsp-url` 可改用其他 RTSP 地址。停止后再次按 Ctrl+C 可结束仍在排队的分析，已写入的成绩和视频保留。

## 输出

默认在 `output/demo16_<时间>/` 创建本次运行的 `成绩.xlsx`。每条确认降落分配一个编号，从 `#00001` 开始，触地时间使用本次接收的视频秒数。沿用 2 米半径靶盘的环分规则，脱靶计 200 分。可以估分时在「分数」列填数字，证据不足以作为正式成绩时在「成绩状态」标为「待复核」。身份、靶盘或落点完全无法确定时，分数留空，编号和视频照常保留。

每条记录对应一份同名 MP4，从可可靠关联到的最早入镜帧持续至触地后 4 秒。常驻运行保留最近 30 秒待识别画面，跨断流或在视频结束时按已有画面截短。进场姿态、脚踝下降和触地支撑证据都达到条件后，才提交片段复核。

拉流分段使用无损编码并保存在运行目录的 `.rtsp_spool/`。已处理且不再用于轨迹或导出的分段会释放。接收进度条原地刷新累计视频秒数、待做姿态识别的分段数、已封存且尚未完成的降落片段数、已写入成绩表的片段数。设置读取时长时显示百分比。处理失败时会报告保留的临时分段位置。

姿态识别默认以 15 FPS 采样，`--analysis-fps` 可在 6–30 之间调整。封存片段后后台按顺序复核和导出，前台继续识别。片段复核与标记视频导出的 tqdm 同样原地刷新。`--replay-dir` 默认使用相同流程回放已封存的 TS 分段。

## 原窗口流程与同源验收

`--pipeline legacy` 启用原窗口流程，显式使用旧分析选项时也会切换到该流程。`--analysis-mode optimized` 在重叠窗口复用同一源帧的原精度深度图、同一裁剪区域的 SCHP 标签和同一候选的粗触地估计。缓存仅在本次推理进程内有效，最大占用 1.25 GiB CPU 内存。原流程的基线模式是 `reference`。

`--profile` 在输出目录写入 `timing.jsonl`。姿态流程汇总姿态、片段跟踪、取证、落点复核和导出的耗时，原窗口流程还记录逐窗模型调用和缓存命中。末行记录总耗时、首条成绩耗时和用于对照的事件签名。原窗口流程的 `parts` 包含基础鞋部调用，`observation_recovery` 包含补检调用。

```bash
# 用已保存的 TS 分段做三组交替对照，输入目录可指向 .rtsp_spool
.venv-demo15/bin/python scripts/benchmark_demo16.py \
  --source output/demo16_recording/.rtsp_spool --duration 30 --output output/demo16_benchmark

# 新采集并保留分段，供 300 秒同源回放
.venv-demo15/bin/python scripts/run_demo16.py --stream-duration 300 --keep-source --output output/demo16_recording

# 单独查看优化版的结果和阶段耗时
.venv-demo15/bin/python scripts/run_demo16.py --replay-dir output/demo16_recording/.rtsp_spool \
  --stream-duration 30 --analysis-mode optimized --profile
```

基准命令接受 `--repeats 1` 用于单次 300 秒配对，并输出 `comparison.json`。报告比较逐事件签名、Excel 内容和视频文件名，耗时中位数缩短至少 35% 时通过性能项。实验性 `--schp-batch 2` 或 `--schp-batch 4` 仅用于优化版离线回放。基准脚本在计时前先逐裁剪比对批量与单样本标签。

2026-11-30 现场录像初测在 MPS 上对同一段 22 秒视频各运行一次。基线用时 1,158.14 秒，缓存版用时 888.37 秒，缩短 23.3%。3 条降落记录、Excel 内容和 3 个 MP4 的 SHA-256 均一致。另对 36 个真实裁剪交替测试三轮，SCHP 单样本、批大小 2 和 4 的耗时中位数分别是 7.08、7.58 和 7.44 秒，输出标签逐像素一致。原窗口流程的这次结果未达到 35% 的性能门槛，300 秒验收尚未运行。

## 降落候选快速筛选

`--candidate-filter landing` 适用于同一时刻只有一位运动员进行降落的机位。它先用便宜的时间约束排除不满足触地条件的轨迹，再用配准后的画面下降、减速和坐姿线索排列复核顺序。遮挡、镜头配准不稳或低空侧入时保留复核。首触和后续证据均确认后，只有可能触地时间都落在该确认区间内的弱候选才会暂缓。后续出现重叠的确认事件时，会回查暂缓的候选。每窗共享场景和深度取证，默认筛选为 `off`。

```bash
.venv-demo15/bin/python scripts/run_demo16.py --analysis-mode optimized --candidate-filter landing --profile

# 三组对照分别运行基线、仅缓存、缓存加快速筛选
.venv-demo15/bin/python scripts/benchmark_demo16.py \
  --source output/demo16_recording/.rtsp_spool --duration 30 --candidate-filter landing \
  --output output/demo16_filter_benchmark
```

单人逐轨复核使用 `--schp-batch 1`。启用 `--profile` 后，`filter_excluded`、`filter_skipped` 和 `filter_rechecked` 分别记录直接排除、确认后跳过和追加复核的数量。场景深度使用窗口级无损临时存储，空间不足时改用原取证流程复核仍可能落地的候选。

```bash
.venv-demo15/bin/python -m unittest discover -s tests -p 'test_demo1[56]*.py' -q
```
