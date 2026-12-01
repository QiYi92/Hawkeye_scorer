"""Show live RTSP paraglider landing tracking in an OpenCV window."""
import argparse
from functools import lru_cache
import logging
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlsplit

import cv2
import numpy as np

from demo13.display_text import draw_label, draw_panel
from demo17.stream import Feed, analyze, capture, select_preview
from demo17.vision import load_pose_analyzer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_URL = 'rtsp://117.141.22.232:8554/live/spl-h265'
WINDOW = 'Demo17 | RTSP Landing Tracker'
LOG = logging.getLogger('demo17')

STATES = {
    'searching': ('等待运动员降落', (235, 235, 235)),
    'approach': ('进场跟踪', (255, 200, 66)),
    'pending': ('触地待确认', (24, 203, 255)),
    'confirmed': ('已确认降落', (94, 229, 108)),
}
SOURCE_STATUS = {
    'connecting': '正在连接视频流',
    'reconnecting': '视频流已中断，正在重连',
    'ended': '录像回放结束',
    'failed': '无法打开录像',
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Demo17 实时降落跟踪')
    parser.add_argument('--rtsp-url', default=DEFAULT_URL)
    parser.add_argument('--replay', type=Path, help='按原速回放本地录像')
    parser.add_argument('--device', default='auto', help='auto、mps、cpu 或 CUDA 设备')
    parser.add_argument('--analysis-fps', type=int, default=15, choices=range(6, 31), metavar='6–30')
    args = parser.parse_args(argv)
    if args.replay is not None:
        if not args.replay.is_file():
            parser.error('回放录像不存在')
    else:
        try:
            source = urlsplit(args.rtsp_url)
            if source.scheme != 'rtsp' or not source.hostname:
                raise ValueError
            source.port
        except ValueError:
            parser.error('请输入有效的 RTSP 地址')
    return args


def load_analyzer(args):
    return load_pose_analyzer(ROOT, args.device, args.analysis_fps, 'demo17')


@lru_cache(maxsize=32)
def panel(state, count):
    canvas = np.zeros((64, 380, 3), dtype=np.uint8)
    draw_panel(canvas, [state, f'已确认 {count} 人     Q / Esc 退出'], max_width=380, size=16)
    return canvas[:62]


def render(raw, result, status, ready, now):
    selection = select_preview(raw, result, now)
    source = selection.frame if selection else raw
    canvas = source.image.copy() if source is not None else np.zeros((540, 960, 3), np.uint8)
    message = STATES['searching'][0]
    count = result.view.count if result else 0
    if selection:
        message, color = STATES[selection.view.state]
        if selection.view.box:
            x1, y1, x2, y2 = selection.view.box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            draw_label(canvas, message, x1, y1, color, size=18)
    elif raw is not None and ready and status == 'live':
        message = '正在分析最新画面'
    if not ready:
        message = '正在加载姿态模型'
    if status in SOURCE_STATUS and (ready or status != 'connecting'):
        message = SOURCE_STATUS[status]
    overlay = panel(message, count)
    height = min(canvas.shape[0], overlay.shape[0])
    width = min(canvas.shape[1], overlay.shape[1])
    canvas[:height, :width] = overlay[:height, :width]
    return canvas


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(message)s')
    cv2.setNumThreads(2)
    os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')
    feed, stop, ready = Feed(), Event(), Event()
    lock = Lock()
    result, failure = None, None

    def publish(preview):
        nonlocal result
        with lock:
            result = preview

    def work():
        analyzer = load_analyzer(args)
        ready.set()
        analyze(feed, stop, analyzer, publish, args.analysis_fps)

    def receive():
        if args.replay is not None:
            while not stop.is_set() and not ready.wait(.1):
                pass
        capture(feed, stop, str(args.replay or args.rtsp_url), args.replay is not None)

    def guarded(function):
        nonlocal failure
        try:
            function()
        except (Exception, SystemExit) as exc:
            with lock:
                failure = str(exc) or type(exc).__name__
            stop.set()

    workers = [Thread(target=guarded, args=(f,), name=name, daemon=True)
               for name, f in (('demo17-capture', receive), ('demo17-pose', work))]
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1100, 620)
    for worker in workers:
        worker.start()
    try:
        last = None
        while not stop.is_set():
            raw, status = feed.snapshot()
            with lock:
                latest = result
            now = monotonic()
            visible = select_preview(raw, latest, now)
            frame = visible.frame if visible else raw
            updated = (frame.sequence if frame else None, visible is not None,
                       status, ready.is_set(), latest.view.count if latest else 0)
            if updated != last:
                cv2.imshow(WINDOW, render(raw, latest, status, ready.is_set(), now))
                last = updated
            if (cv2.waitKey(15) & 0xFF) in (27, ord('q'), ord('Q')):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:  # Cocoa can remove the window during waitKey.
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        cv2.destroyAllWindows()
        for worker in workers:
            worker.join(timeout=.15)
    if failure:
        LOG.error('Demo17 运行失败，%s', failure)
        return 1
    return int(feed.snapshot()[1] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
