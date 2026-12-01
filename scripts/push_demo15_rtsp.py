"""将 Demo15 成品预测视频按原速循环发布为 H.265 RTSP 流。"""
import argparse
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import threading
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = 'rtsp://117.141.22.232:8554/live/spl-h265-demo15-check'


def check_dependencies(url=DEFAULT_URL):
    parsed = urlparse(url)
    if parsed.scheme != 'rtsp' or not parsed.hostname:
        raise ValueError('视频流地址必须是有效的 rtsp:// 地址')
    for name in ('ffmpeg', 'ffprobe'):
        if not shutil.which(name):
            raise RuntimeError(f'缺少 {name}，请先安装 FFmpeg（macOS：brew install ffmpeg）')
    result = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('无法查询 FFmpeg 编码器，请检查 FFmpeg 安装')
    if 'libx265' not in result.stdout:
        raise RuntimeError('当前 FFmpeg 不支持 libx265 H.265 编码器')


def build_command(video, url=DEFAULT_URL, once=False):
    video = Path(video).expanduser()
    if not video.is_absolute():
        video = ROOT / video
    if not video.is_file():
        raise ValueError(f'预测视频不存在：{video}')
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                             '-show_entries', 'stream=avg_frame_rate', '-of', 'json', str(video)],
                            capture_output=True, text=True)
    try:
        rate = json.loads(result.stdout)['streams'][0]['avg_frame_rate']
        numerator, denominator = map(float, rate.split('/'))
        fps = numerator / denominator
        if result.returncode or not math.isfinite(fps) or fps <= 0:
            raise ValueError()
    except (KeyError, IndexError, ValueError, ZeroDivisionError, TypeError) as error:
        raise ValueError(f'无法读取预测视频帧率：{video}') from error
    command = ['ffmpeg', '-hide_banner', '-nostdin', '-re']
    if not once:
        command += ['-stream_loop', '-1']
    return command + ['-i', str(video), '-map', '0:v:0', '-an',
                      '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx265',
                      '-preset', 'ultrafast', '-tune', 'zerolatency', '-crf', '28',
                      '-pix_fmt', 'yuv420p', '-g', str(max(1, round(fps))),
                      '-x265-params', 'repeat-headers=1', '-f', 'rtsp',
                      '-rtsp_transport', 'tcp', '-rw_timeout', '10000000', url]


class PushSession:
    def __init__(self, video, url=DEFAULT_URL, once=False):
        self.process = subprocess.Popen(build_command(video, url, once), start_new_session=True)
        self.stopping = False
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()
        print(f'Demo15：开始推送到 {url}，Ctrl+C 停止。', flush=True)

    def _monitor(self):
        code = self.process.wait()
        if code and not self.stopping:
            print(f'Demo15 推送失败：FFmpeg 退出码 {code}，请检查上方日志。', file=sys.stderr, flush=True)

    def wait(self):
        code = self.process.wait()
        if code:
            raise RuntimeError(f'RTSP 推送失败，FFmpeg 退出码 {code}')

    def stop(self):
        self.stopping = True
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.monitor.join(timeout=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--url', default=DEFAULT_URL)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    session = None
    try:
        check_dependencies(args.url)
        if args.dry_run:
            print(shlex.join(build_command(args.video, args.url, args.once)))
        else:
            session = PushSession(args.video, args.url, args.once)
            session.wait()
    except KeyboardInterrupt:
        print('\nDemo15：已停止推送。', flush=True)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f'Demo15 推送失败：{error}', file=sys.stderr)
        return 1
    finally:
        if session:
            session.stop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
