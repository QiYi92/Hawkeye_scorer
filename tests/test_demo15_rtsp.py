"""RTSP command construction and Demo15 lifecycle regression tests."""
import json
import runpy
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import push_demo15_rtsp as push
import run_demo15 as demo


class RtspTests(unittest.TestCase):
    def test_command_preserves_spaced_path_and_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / 'prediction with spaces.mp4'
            video.touch()
            probe = Mock(returncode=0, stdout=json.dumps({'streams': [{'avg_frame_rate': '30000/1001'}]}))
            with patch.object(push.subprocess, 'run', return_value=probe):
                command = push.build_command(video)
                self.assertEqual(command[command.index('-i') + 1], str(video))
                self.assertIn('-stream_loop', command)
                self.assertEqual(command[-1], push.DEFAULT_URL)
                self.assertEqual(command[command.index('-g') + 1], '30')
                self.assertIn('libx265', command)
                self.assertNotIn('-stream_loop', push.build_command(video, once=True))

    def test_missing_input_and_dependency(self):
        with self.assertRaises(ValueError):
            push.build_command('/missing/prediction.mp4')
        with patch.object(push.shutil, 'which', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'ffmpeg'):
                push.check_dependencies()
        with self.assertRaises(ValueError):
            push.check_dependencies('https://example.com')

    def test_cli_defaults_and_conflict(self):
        self.assertFalse(demo.parse_args([]).push_rtsp)
        self.assertEqual(demo.parse_args(['--push-rtsp']).rtsp_url, push.DEFAULT_URL)
        with self.assertRaises(SystemExit):
            demo.parse_args(['--push-rtsp', '--no-export'])

    def test_batch_pushes_last_export_after_run(self):
        args = demo.parse_args(['--video-dir', 'training_video', '--push-rtsp'])
        session = Mock()
        def completed_run(args):
            args._last_overlay = Path('/last/video_overlay.mp4')
            return Path('/run')
        with patch.object(demo, 'check_dependencies'), patch.object(demo, '_run', side_effect=completed_run), patch.object(demo, 'PushSession', return_value=session) as start:
            self.assertEqual(demo.run(args), Path('/run'))
            start.assert_called_once_with(Path('/last/video_overlay.mp4'), push.DEFAULT_URL)
            session.wait.assert_called_once()
            session.stop.assert_called_once()

    def test_existing_preview_session_is_reused_and_cleaned(self):
        args = demo.parse_args(['--push-rtsp'])
        session = Mock()
        session.wait.side_effect = KeyboardInterrupt
        def completed_run(args):
            args._push_session = session
        with patch.object(demo, 'check_dependencies'), patch.object(demo, '_run', side_effect=completed_run), patch.object(demo, 'PushSession') as start:
            with self.assertRaises(KeyboardInterrupt):
                demo.run(args)
            start.assert_not_called()
            session.stop.assert_called_once()

    def test_chinese_entry_exposes_configuration(self):
        settings = runpy.run_path(str(Path(__file__).resolve().parents[1] / '15_demo_深度辅助首次触地复核.py'))
        self.assertIsInstance(settings['开启视频推送'], bool)
        self.assertEqual(settings['视频流地址'], push.DEFAULT_URL)

    def test_stop_kills_unresponsive_child(self):
        session = push.PushSession.__new__(push.PushSession)
        session.process = Mock()
        session.monitor = Mock()
        session.process.poll.return_value = None
        session.process.wait.side_effect = [subprocess.TimeoutExpired('ffmpeg', 5), 0]
        session.stop()
        session.process.terminate.assert_called_once()
        session.process.kill.assert_called_once()
        session.monitor.join.assert_called_once()

    def test_disabled_push_does_not_start_or_wait(self):
        args = demo.parse_args([])
        with patch.object(demo, '_run', return_value=Path('/run')), patch.object(demo, 'PushSession') as start, patch.object(demo, 'check_dependencies') as check:
            self.assertEqual(demo.run(args), Path('/run'))
            start.assert_not_called()
            check.assert_not_called()

    def test_failed_process_reports_failure(self):
        with patch.object(push, 'build_command', return_value=['ffmpeg']), patch.object(push.subprocess, 'Popen') as popen:
            popen.return_value.wait.return_value = 1
            session = push.PushSession('/video.mp4')
            try:
                with self.assertRaises(RuntimeError):
                    session.wait()
            finally:
                session.stop()


if __name__ == '__main__':
    unittest.main()
