"""VS Code 中文入口，自动使用项目的 .venv-demo15。"""
import os
from pathlib import Path
import sys

项目根目录 = Path(__file__).resolve().parent
视频流地址 = 'rtsp://117.141.22.232:8554/live/spl-h265'
读取范围秒数 = 60  # 正整数秒；改为 False 后持续运行，按 Ctrl+C 停止
推理设备 = 'mps'

if __name__ == '__main__':
    独立环境 = 项目根目录/'.venv-demo15'
    if Path(sys.prefix).resolve() != 独立环境.resolve():
        独立解释器 = 独立环境/'bin'/'python'
        if not 独立解释器.is_file():
            raise SystemExit('Demo16 失败：缺少 .venv-demo15 独立环境，请按 docs/demo16.md 配置。')
        os.execv(str(独立解释器), [str(独立解释器), '-u', str(Path(__file__).resolve()), *sys.argv[1:]])
    if 读取范围秒数 is not False and (type(读取范围秒数) is not int or 读取范围秒数 <= 0):
        raise SystemExit('Demo16 失败：读取范围秒数须为正整数或 False。')
    sys.path.insert(0, str(项目根目录/'scripts'))
    from run_demo16 import main

    参数 = ['--rtsp-url', 视频流地址, '--stream-duration', str(读取范围秒数), '--device', 推理设备]
    raise SystemExit(main([*参数, *sys.argv[1:]]))
