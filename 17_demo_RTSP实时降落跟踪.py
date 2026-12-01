"""VS Code 入口，自动使用项目的 .venv-demo15。"""
import os
from pathlib import Path
import sys

项目根目录 = Path(__file__).resolve().parent
视频流地址 = 'rtsp://117.141.22.232:8554/live/spl-h265'
推理设备 = 'auto'
分析帧率 = 15

if __name__ == '__main__':
    独立环境 = 项目根目录/'.venv-demo15'
    if Path(sys.prefix).resolve() != 独立环境.resolve():
        独立解释器 = 独立环境/'bin'/'python'
        if not 独立解释器.is_file():
            raise SystemExit('Demo17 缺少 .venv-demo15，请按 docs/demo17.md 配置。')
        os.execv(str(独立解释器), [str(独立解释器), '-u', str(Path(__file__).resolve()), *sys.argv[1:]])

    sys.path.insert(0, str(项目根目录/'scripts'))
    from run_demo17 import main

    参数 = ['--rtsp-url', 视频流地址, '--device', 推理设备, '--analysis-fps', str(分析帧率)]
    raise SystemExit(main([*参数, *sys.argv[1:]]))
