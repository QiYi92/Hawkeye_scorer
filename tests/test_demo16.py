"""Regression tests for live time limits, athlete ordering, and publication."""
from contextlib import redirect_stderr
from pathlib import Path
from io import StringIO
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))

from demo15.core import ContactConfig
from demo15.extraction import observe_frames
from demo16.analysis import Landing, PendingFrame, StreamAnalyzer
from demo16.inference import EvidenceCache, FrameInference, InferenceStats
from demo16.output import Results
from demo16.profile import RunProfile
from demo16.progress import frame_progress, media_progress
from demo16.stream import SHOT_END, Capture, MediaClock, VideoFrame, capture_command
from benchmark_demo16 import compare_runs
from run_demo16 import parse_args, replay


def probe(pts, fps='25/1'):
    return {'streams': [{'avg_frame_rate': fps}], 'frames': [
        {'best_effort_timestamp_time': str(time), 'width': 64, 'height': 48} for time in pts
    ]}


def ref(i, time, path=Path('segment.ts')):
    return VideoFrame(path, i, time, 10., (64, 48), i == 0, 'source_pts')


def contact(i, time, target_hit='miss'):
    return {'status': 'confirmed_estimate', 'mode': 'fusion', 'target_hit': target_hit,
            'point_precision': 'coarse', 'event': {'frame_id': i, 'timestamp': time, 'point_px': [20, 20]}}


class InputTests(unittest.TestCase):
    def test_defaults_and_continuous_override(self):
        defaults = parse_args([])
        self.assertEqual(defaults.rtsp_url, 'rtsp://117.141.22.232:8554/live/spl-h265')
        self.assertEqual(defaults.stream_duration, 300)
        self.assertEqual(defaults.analysis_mode, 'reference')
        entry_duration = runpy.run_path(str(ROOT/'16_demo_RTSP实时降落计分.py'))['读取范围秒数']
        self.assertTrue(entry_duration is False or (type(entry_duration) is int and entry_duration > 0))
        self.assertEqual(parse_args(['--stream-duration', '4']).stream_duration, 4)
        self.assertIsNone(parse_args(['--stream-duration', 'False']).stream_duration)
        with self.assertRaises(SystemExit):
            parse_args(['--stream-duration', '0'])

    def test_clock_preserves_frame_order_and_counts_only_received_media(self):
        clock = MediaClock()
        first = list(clock.frames(Path('first'), probe([100, 100.04, 100.08]), .24))
        adjacent = list(clock.frames(Path('next'), probe([100.12, 100.16]), .24))
        clock.discontinuity()
        last = list(clock.frames(Path('restarted'), probe([5, 5.04, 5.08]), .24))
        self.assertEqual([round(frame.time, 2) for frame in first + adjacent + last],
                         [0., .04, .08, .12, .16, .20])
        self.assertEqual([frame.discontinuity for frame in first + adjacent + last],
                         [True, False, False, False, False, True])
        self.assertAlmostEqual(clock.end, .24)

    def test_pts_gap_never_continues_an_athlete_track(self):
        clock = MediaClock()
        frames = list(clock.frames(Path('gap'), probe([100, 100.04, 102, 102.04], fps='0/0'), None))
        self.assertEqual([frame.discontinuity for frame in frames], [True, False, True, False])
        self.assertEqual([round(frame.time, 2) for frame in frames], [0., .04, .08, .12])

    def test_replay_resets_between_connections_and_preserves_source_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root/name/'00000000.ts' for name in ('00000', '00001')]
            for path in paths:
                path.parent.mkdir()
                path.touch()
            analyzer = Mock()
            with patch('run_demo16.probe_segment', side_effect=[probe([10., 10.04]), probe([0., .04, .08])]):
                clock = replay(root, .16, analyzer)
            batches = [call.args[0] for call in analyzer.consume.call_args_list]
            self.assertEqual([len(batch) for batch in batches], [2, 2])
            self.assertTrue(all(batch[0].discontinuity for batch in batches))
            self.assertTrue(all(path.exists() for path in paths))
            self.assertAlmostEqual(clock.end, .16)
            analyzer.finish.assert_called_once()

    def test_capture_limit_and_stop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIn('-segment_list', capture_command('rtsp://test/stream', root))
            capture = Capture('rtsp://test/stream', root/'spool', None)

            def receive(path):
                capture.stop()
                return 0

            with patch.object(capture, '_capture_connection', side_effect=receive) as attempt:
                capture.start()
                self.assertIsNone(capture.queue.get(timeout=5))
                capture.wait()
            attempt.assert_called_once()
            self.assertIsNone(capture.error)

    def test_pose_capture_signals_disconnection_before_retry(self):
        with TemporaryDirectory() as directory:
            capture = Capture('rtsp://test/stream', Path(directory)/'spool', None, notify_disconnect=True)
            with patch.object(capture, '_capture_connection', return_value=1):
                capture.start()
                try:
                    self.assertIs(capture.queue.get(timeout=5), SHOT_END)
                finally:
                    capture.stop()
                    capture.wait()
            self.assertIsNone(capture.queue.get(timeout=5))

    def test_reconnect_retains_duration_and_drains_before_end(self):
        with TemporaryDirectory() as directory:
            capture = Capture('rtsp://test/stream', Path(directory)/'spool', .16)

            def receive(path):
                pts = [100., 100.04] if capture.clock.end < .01 else [4., 4.04, 4.08]
                frames = tuple(capture.clock.frames(path/'file.ts', probe(pts), capture.limit))
                capture.queue.put(frames)
                return 1

            with patch.object(capture, '_capture_connection', side_effect=receive) as attempt, \
                 patch.object(capture.stopping, 'wait'):
                capture.start()
                first = capture.queue.get(timeout=5)
                second = capture.queue.get(timeout=5)
                self.assertIsNone(capture.queue.get(timeout=5))
                capture.wait()
            self.assertEqual(attempt.call_count, 2)
            self.assertIsNone(capture.error)
            self.assertTrue(second[0].discontinuity)
            self.assertEqual([round(frame.time, 2) for frame in first + second], [0, .04, .08, .12])
            self.assertAlmostEqual(capture.clock.end, .16)

    def test_auto_stop_trims_last_segment_without_another_connection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, trailing = root/'first.ts', root/'trailing.ts'
            first.touch()
            trailing.touch()
            process = Mock(stdout=StringIO('first.ts,0,.16\ntrailing.ts,.16,.20\n'))
            process.poll.return_value = 0
            on_received = Mock()
            capture = Capture('rtsp://test/stream', root, .08, on_received=on_received)
            with patch('demo16.stream.subprocess.Popen', return_value=process), \
                 patch('demo16.stream.probe_segment', return_value=probe([10., 10.04, 10.08, 10.12])), \
                 patch.object(capture, '_quit') as quit_process:
                capture._capture_connection(root)
            self.assertEqual(len(capture.queue.get_nowait()), 2)
            self.assertTrue(capture.queue.empty())
            self.assertAlmostEqual(capture.clock.end, .08)
            self.assertFalse(trailing.exists())
            quit_process.assert_called_once_with(process)
            on_received.assert_called_once_with(.08, 1)


class AnalysisTests(unittest.TestCase):
    def test_frame_callbacks_count_observed_people_and_all_scene_frames(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        mask = np.ones(image.shape[:2], dtype=np.uint8)
        person = dict(track_id=1, confidence=.9, bbox=[0, 0, 64, 48],
                      mask=np.packbits(mask), shape=mask.shape)
        parser = Mock()
        parser.parse.side_effect = lambda crop: np.zeros(crop.shape[:2], dtype=np.uint8)
        models = Mock(depth=None, parser=parser)
        times = dict.fromkeys(('scene', 'ring_preview', 'parts', 'observation_recovery', 'depth'), 0.)
        scene_done, candidate_done = Mock(), Mock()
        observe_frames([(image, i*.1, 'source_pts') for i in range(3)],
                       [[person], [], [person]], {7: [person, None, person]}, (64, 48), models,
                       times, ['test']*3, candidate_frame_done=candidate_done, frame_done=scene_done)
        self.assertEqual(scene_done.call_count, 3)
        self.assertEqual([args for args, _ in candidate_done.call_args_list], [(7,), (7,)])

    def test_distinct_landings_sorted_once_and_walkers_rejected(self):
        published = []
        analyzer = StreamAnalyzer(ROOT, 'cpu', ContactConfig(), published.append)
        analyzer.models = type('Models', (), {'parser': None})()
        analyzer.motion = {}
        analyzer.reported = set()
        analyzer.consumed_until = 0.
        analyzer.frames = [PendingFrame(ref(i, i/10), [
            {'candidate_id': key, 'bbox': [i%5, 0, 24+i%5, 24]} for key in (0, 1, 2)
        ]) for i in range(40)]
        event_frames = {0: 24, 1: 17, 2: 15}

        def observations(frames, detections, streams, size, models, times, reasons, *,
                         candidate_frame_done, frame_done, inference_for=None):
            tracks = {}
            for key in streams:
                is_walker = key == 2
                tracks[key] = [
                    {'candidate': key, 'frame_id': i, 'timestamp': i/10,
                     'person_bbox': [0, 0, 20, 56] if is_walker else [0, 0, 32, 48],
                     'feet': [{'point': [30, 36]}], 'target': {}}
                    for i in range(len(analyzer.frames))
                ]
            for i in range(len(analyzer.frames)):
                for key, sequence in streams.items():
                    if sequence[i] is not None:
                        candidate_frame_done(key)
                frame_done()
            return [], tracks, {}, [], [], [], (32, 24)

        def estimate_track(rows, mode, config):
            n = event_frames[rows[0]['candidate']]
            return contact(n, n/10)

        def finalize(video, rows, config, modes, cache, root, device, **kwargs):
            results = kwargs.get('estimates') or {'fusion': estimate_track(rows, 'fusion', config)}
            return results, rows, {}, {}

        with patch('demo16.analysis.observe_frames', side_effect=observations), \
             patch('demo16.analysis.estimate', side_effect=estimate_track), \
             patch('demo15.core.estimate', side_effect=estimate_track) as role_estimate, \
             patch('demo16.analysis.add_depth_features'), \
             patch('demo16.analysis.analyze_modes', side_effect=finalize):
            analyzer._analyze(3.)
            analyzer.consumed_until = 3.
            analyzer._analyze(float('inf'))
        self.assertEqual([item.result['event']['frame_id'] for item in published], [17, 24])
        self.assertEqual(role_estimate.call_count, 3)
        expected = [item.result for item in published]
        published.clear()
        analyzer.optimized = True
        analyzer.consumed_until = 0.
        analyzer.reported.clear()
        with patch('demo16.analysis.observe_frames', side_effect=observations), \
             patch('demo16.analysis.estimate', side_effect=estimate_track), \
             patch('demo15.core.estimate', side_effect=AssertionError('已计算过粗触地')), \
             patch('demo16.analysis.add_depth_features'), \
             patch('demo16.analysis.analyze_modes', side_effect=finalize):
            analyzer._analyze(3.)
            analyzer.consumed_until = 3.
            analyzer._analyze(float('inf'))
        self.assertEqual([item.result for item in published], expected)


class OutputTests(unittest.TestCase):
    def test_usable_ten_second_clip_and_matching_scores_in_one_workbook(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            profile = RunProfile(output, 'optimized', 'cpu', 1)
            profile.start()
            results = Results(output, profile)
            recorded = []
            results.on_recorded = recorded.append
            self.assertEqual(load_workbook(output/'成绩.xlsx').active.max_row, 1)
            frames = [ref(i, i/10) for i in range(130)]
            rows = [{'frame_id': i, 'feet': [], 'target': {}} for i in range(len(frames))]
            bars = {'#00001': Mock(), '#00002': Mock()}
            with patch('demo16.output.frame_progress') as progress, \
                 patch('demo16.output.read_images', side_effect=lambda items: (
                    np.zeros((48, 64, 3), np.uint8) for _ in items)), \
                 patch('demo16.output.annotate', side_effect=lambda image, *args, **kwargs: image):
                progress.return_value.__enter__.return_value = bars
                results.publish(Landing(frames, rows, contact(75, 7.5), 3.))
                results.publish(Landing(frames, rows, contact(80, 8., 'unknown'), 3.))
            progress.assert_any_call('标记视频导出进度', {'#00001': 101})
            self.assertEqual(recorded, [1, 2])
            self.assertEqual(bars['#00001'].update.call_count, 101)
            sheet = load_workbook(output/'成绩.xlsx').active
            self.assertEqual(list(sheet.values)[1:], [
                ('#00001', 7.5, 200, '已计分', '#00001.mp4'),
                ('#00002', 8, None, '待确认', '#00002.mp4'),
            ])
            self.assertEqual(len(list(output.glob('*.xlsx'))), 1)
            self.assertEqual([event['score'] for event in profile.events], [200, None])
            self.assertEqual([event['contact']['index'] for event in profile.events], [75, 80])
            self.assertEqual(profile.events[0]['clip_frames'], 101)
            video = cv2.VideoCapture(str(output/'#00001.mp4'))
            try:
                seconds = video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)
                self.assertAlmostEqual(seconds, 10., delta=.15)
                self.assertTrue(video.read()[0])
            finally:
                video.release()


class InferenceTests(unittest.TestCase):
    def test_reuses_exact_crops_and_full_precision_depth_across_windows(self):
        image = np.zeros((48, 64, 3), np.uint8)
        source = ref(1, .1)
        cache, stats = EvidenceCache(), InferenceStats()
        parser = Mock()
        parser.parse.side_effect = lambda crop: np.full(crop.shape[:2], 2, np.uint8)
        predict = Mock(return_value=np.arange(8, dtype=np.float32).reshape(2, 4) + .123456)
        first = FrameInference(source, image, stats, cache)
        second = FrameInference(source, image.copy(), stats, cache)
        np.testing.assert_array_equal(first.depth(predict), second.depth(predict))
        crop_a, crop_b = image[1:3, 2:6], second.frame[1:3, 2:6]
        labels = first.parser(parser, 'schp_coarse').parse(crop_a)
        cached = second.parser(parser, 'schp_recovery').parse(crop_b)
        np.testing.assert_array_equal(labels, cached)
        self.assertFalse(cached.flags.writeable)
        predict.assert_called_once()
        parser.parse.assert_called_once()
        self.assertEqual(stats.hits, {'depth': 1, 'schp_recovery': 1})

    def test_small_cache_keeps_newer_frames_and_disconnect_clears_them(self):
        older, newer = ref(0, 0.), ref(1, .1)
        cache = EvidenceCache(4)
        data = np.zeros(4, np.uint8)
        cache.store(older, ('depth',), data)
        cache.store(newer, ('depth',), data)
        cache.store(older, ('depth',), data)
        self.assertIsNone(cache.get(older, ('depth',)))
        self.assertIsNotNone(cache.get(newer, ('depth',)))
        self.assertEqual(cache.peak, 4)
        cache.discard_before(.2)
        self.assertEqual(cache.bytes, 0)
        cache.store(newer, ('depth',), data)
        cache.clear()
        self.assertIsNone(cache.get(newer, ('depth',)))

    def test_batch_audit_rejects_different_labels_and_runtime_falls_back(self):
        image = np.zeros((48, 64, 3), np.uint8)
        crops = (image[:10, :10], image[:10, 10:20])
        parser = Mock()
        parser.parse.side_effect = lambda crop: np.zeros(crop.shape[:2], np.uint8)
        parser.parse_batch.return_value = [np.ones((10, 10), np.uint8)] * 2
        cache, stats = EvidenceCache(), InferenceStats()
        with self.assertRaisesRegex(ValueError, '批量结果与单帧不同'):
            FrameInference(ref(0, 0.), image, stats, cache, 2, True).prefetch(parser, crops)
        parser.parse_batch.side_effect = RuntimeError('unsupported')
        inference = FrameInference(ref(0, 0.), image, stats, cache, 2)
        self.assertEqual(inference.prefetch(parser, crops), {})
        self.assertFalse(inference.parser(parser, 'schp_coarse').parse(crops[0]).any())
        self.assertEqual(stats.calls['schp_batch_fallback'], 1)

    def test_benchmark_requires_equal_events_even_when_faster(self):
        base = dict(media_seconds=22, events=[{'point_px': [20, 20]}], elapsed_seconds=100,
                    first_result_seconds=30)
        faster = dict(base, elapsed_seconds=60)
        altered = dict(faster, events=[{'point_px': [20, 21]}])
        workbook, clips = [('row',)], ['#00001.mp4']
        with patch('benchmark_demo16.read_run', side_effect=[(base, workbook, clips), (faster, workbook, clips)]):
            result = compare_runs(['reference'], ['optimized'])
        self.assertTrue(result['events_match'])
        self.assertTrue(result['speed_pass'])
        with patch('benchmark_demo16.read_run', side_effect=[(base, workbook, clips), (altered, workbook, clips)]):
            result = compare_runs(['reference'], ['optimized'])
        self.assertFalse(result['events_match'])


class ProgressTests(unittest.TestCase):
    def test_frame_progress_refreshes_in_place(self):
        terminal = StringIO()
        with redirect_stderr(terminal), patch.object(terminal, 'isatty', return_value=True):
            with frame_progress('逐帧分析进度', {'候选轨迹 7': 2}) as bars:
                bar = bars['候选轨迹 7']
                bar.update()
                bar.refresh()
        output = terminal.getvalue()
        self.assertIn('\r逐帧分析进度 · 候选轨迹 7', output)
        self.assertIn('50%', output)
        self.assertNotIn('\n', output)

    def test_media_progress_reports_seconds_with_or_without_a_limit(self):
        for total, expected in ((5, '2.25/5 秒'), (None, '2.25 秒')):
            with self.subTest(total=total):
                terminal = StringIO()
                with redirect_stderr(terminal), patch.object(terminal, 'isatty', return_value=True):
                    with media_progress('已接收视频', total, show_counts=True) as update:
                        update(1.5, 1)
                        update(2.25, 2)
                        update(5, 0)
                        update(processing=1)
                        update(processing=0, recorded=1)
                output = terminal.getvalue()
                self.assertIn(expected, output)
                self.assertIn('待处理 2 段, 处理队列 0 段, 已记录 0 段', output)
                self.assertIn('待处理 0 段, 处理队列 1 段, 已记录 0 段', output)
                self.assertIn('待处理 0 段, 处理队列 0 段, 已记录 1 段', output)
                self.assertEqual(output.count('\n'), 1)


if __name__ == '__main__':
    unittest.main()
