"""Coverage for candidate scheduling and shared evidence in the live analyzer."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))

from demo15.core import ContactConfig, add_depth_features, apply_frame_depth, prepare_depth_features
from demo15.extraction import observe_frames
from demo16.analysis import PendingFrame, StreamAnalyzer
from demo16.candidates import Candidate, motion_signal, rank_candidates, review_in_order, shortlist, verified_interval
from demo16.scene import SceneStorageError, SceneStore
from demo16.stream import VideoFrame
from run_demo16 import parse_args


def frame_rows(timestamps):
    return [dict(timestamp=t, camera_stable=True, camera_segment=0, camera_transform=np.eye(3).tolist())
            for t in timestamps]


def person(x, y, width=30, height=80):
    return {'bbox': [x, y, x+width, y+height]}


def landing(rows, frame, start, finish, *, complete=True):
    event = dict(frame_id=frame, timestamp=rows[frame]['timestamp'], foot_track_id=0,
                 camera_segment=0, confirmation_frame=finish,
                 motion_diagnostics={'counter_evidence_complete': complete})
    diagnostics = [dict(frame_id=frame, foot_track_id=0, state='support_confirmed',
                        evidence_frames=[start, frame, finish])]
    return rows, dict(status='confirmed_estimate', event=event, candidate_diagnostics=diagnostics)


def weak(key, *times):
    return Candidate(key, times, False, False, (False, False, 0.), False)


class LandingFilterTests(unittest.TestCase):
    def test_filter_is_opt_in_and_independent_of_caching(self):
        self.assertEqual(parse_args([]).candidate_filter, 'off')
        args = parse_args(['--candidate-filter', 'landing', '--analysis-mode', 'optimized'])
        self.assertEqual((args.candidate_filter, args.analysis_mode), ('landing', 'optimized'))

    def test_shortlist_only_rejects_missing_observations_or_role_geometry(self):
        timestamps = [i/30 for i in range(24)]
        full = [person(i, 20, width=50) for i in range(len(timestamps))]
        truncated = [item if i <= 16 else None for i, item in enumerate(full)]
        walker = [person(i, 20) for i in range(len(timestamps))]
        candidates = shortlist({1: full, 2: truncated, 3: walker}, timestamps, .49, .51, ContactConfig(), set())
        self.assertEqual(set(candidates), {1})
        self.assertEqual(candidates[1].times, (.5,))
        self.assertTrue(candidates[1].seated)

    def test_acceleration_orders_descent_and_preserves_level_side_approach(self):
        timestamps = [i/32 for i in range(33)]
        rows = frame_rows(timestamps)
        falling = [person(0, 100+100*t-45*t*t) for t in timestamps]
        steady = [person(0, 100+55*t) for t in timestamps]
        seated = [person(100*t, 100, width=50) for t in timestamps]
        motion = motion_signal(falling, rows, .5, timestamps)
        self.assertEqual(motion[:2], (True, True))
        self.assertTrue(motion_signal(steady, rows, .5, timestamps)[1])
        streams = {1: seated, 2: falling}
        candidates = {1: Candidate(1, (.5,), True, False), 2: Candidate(2, (.5,), False, False)}
        ranked = rank_candidates(candidates, streams, rows, timestamps)
        self.assertEqual([c.key for c in ranked], [2, 1])
        self.assertFalse(ranked[1].weak)

    def test_camera_motion_is_compensated_and_missing_samples_remain_uncertain(self):
        timestamps = [i/32 for i in range(33)]
        rows = frame_rows(timestamps)
        for i, row in enumerate(rows):
            row['camera_transform'][1][2] = 3*i
        boxes = [person(15, 120+3*i) for i in range(len(timestamps))]
        self.assertLess(motion_signal(boxes, rows, .5, timestamps)[2], 1e-10)
        rows[15]['camera_stable'] = False
        self.assertIsNone(motion_signal(boxes, rows, .5, timestamps))
        rows[15]['camera_stable'] = True
        boxes[13:17] = [None]*4
        self.assertIsNone(motion_signal(boxes, rows, .5, timestamps))

    def test_weak_candidate_inside_one_covered_episode_is_skipped(self):
        rows = frame_rows([i/10 for i in range(11)])
        first = Candidate(1, (.4,), False, True)
        other = weak(2, .4, .6)
        next_athlete = weak(3, .6, .8)
        results = {1: landing(rows, 4, 3, 6), 3: landing(rows, 8, 7, 10)}
        evaluated = []
        counters = Counter()

        def review(key):
            evaluated.append(key)
            return results.get(key)

        accepted = review_in_order([first, other, next_athlete], review, counters)
        self.assertEqual(evaluated, [1, 3])
        self.assertEqual(list(accepted), [1, 3])
        self.assertEqual(counters['skipped'], 1)

    def test_unconfirmed_leader_or_incomplete_contact_keeps_backups(self):
        rows = frame_rows([i/10 for i in range(11)])
        first, backup = Candidate(1, (.4,), False, True), weak(2, .4)
        for leader in (None, landing(rows, 4, 3, 6, complete=False)):
            counters = Counter()
            evaluated = []
            def review(key):
                evaluated.append(key)
                return leader if key == 1 else landing(rows, 4, 3, 7)
            review_in_order([first, backup], review, counters)
            self.assertEqual(evaluated, [1, 2])
            self.assertEqual(counters['skipped'], 0)

    def test_overlapping_confirmed_competitor_reopens_deferred_candidate(self):
        rows = frame_rows([i/10 for i in range(11)])
        first = Candidate(1, (.4,), False, True)
        later = Candidate(3, (.5,), True, False)
        results = {1: landing(rows, 4, 3, 6), 3: landing(rows, 5, 4, 7, complete=False)}
        evaluated = []

        def review(key):
            evaluated.append(key)
            return results.get(key)

        counters = Counter()
        review_in_order([first, weak(2, .5), later], review, counters)
        self.assertEqual(evaluated, [1, 3, 2])
        self.assertEqual(counters['skipped'], 0)

    def test_confirmation_spanning_unstable_camera_cannot_claim_episode(self):
        rows = frame_rows([i/10 for i in range(11)])
        rows[5]['camera_stable'] = False
        self.assertIsNone(verified_interval(*landing(rows, 4, 3, 6)))


class SharedSceneTests(unittest.TestCase):
    def test_scratch_failure_preserves_the_remaining_candidates(self):
        analyzer = StreamAnalyzer(Path.cwd(), 'cpu', ContactConfig(), lambda *_: None, candidate_filter=True)
        analyzer.models = object()
        analyzer.motion, analyzer.reported = {}, set()
        analyzer.consumed_until = 0.
        for i in range(19):
            items = [dict(person(i, 20, width=50), candidate_id=1)]
            if i < 4:
                items.append(dict(person(i*4, 20, width=50), candidate_id=2))
            frame = VideoFrame(Path('test.ts'), i, i/30, 30., (120, 100), i == 0, 'source_pts')
            analyzer.frames.append(PendingFrame(frame, items))
        with patch.object(analyzer, '_collect_prioritized', side_effect=SceneStorageError('test')), \
                patch.object(analyzer, '_collect_all', return_value={}) as fallback:
            analyzer._analyze(1.)
        self.assertEqual(set(fallback.call_args.args[3]), {1})

    def test_native_scene_round_trip_and_storage_errors(self):
        depth = np.arange(12, dtype=np.float32).reshape(3, 4) + np.float32(.3245)
        terrain = depth > 4
        with TemporaryDirectory() as directory:
            with SceneStore(directory, 2, (4, 3)) as store:
                store.save(0, terrain, depth)
                store.save(1, ~terrain, depth + 1)
                initial = store.read(0)
                np.testing.assert_array_equal(initial[0], terrain)
                np.testing.assert_array_equal(initial[1], depth)
                self.assertEqual(initial[1].dtype, np.float32)
                with self.assertRaises(SceneStorageError):
                    store.read(2)
            with patch('demo16.scene.SCENE_LIMIT_BYTES', 1):
                with self.assertRaises(SceneStorageError):
                    SceneStore(directory, 2, (4, 3))

    def test_reused_scene_and_ground_model_preserve_foot_evidence(self):
        size = (64, 48)
        image = np.zeros((48, 64, 3), np.uint8)
        depth = np.full(image.shape[:2], 3.125, np.float32)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[5:40, 12:42] = 1
        observation = dict(track_id=1, confidence=1., bbox=[12, 5, 42, 40],
                           mask=np.packbits(mask), shape=mask.shape)
        timestamps = [i/30 for i in range(7)]
        sequence = [observation]*7
        sequence[2] = None
        detections = [[observation] if item else [] for item in sequence]
        source = [(image, t, 'source_pts') for t in timestamps]

        def parse(crop):
            labels = np.zeros(crop.shape[:2], dtype=np.uint8)
            labels[-12:-8, 12:18] = 2
            return labels

        models = SimpleNamespace(depth=object(), device='cpu', parser=SimpleNamespace(parse=parse))

        def observe(src, streams, **kwargs):
            times = dict.fromkeys(('scene', 'ring_preview', 'parts', 'observation_recovery', 'depth'), 0.)
            return observe_frames(src, detections, streams, size, models, times, ['test']*7, **kwargs)

        camera = dict(camera_stable=True, camera_moved=False, camera_segment=0, camera_transform=np.eye(3).tolist())
        with TemporaryDirectory() as directory, SceneStore(directory, 7, size) as store, \
                patch('demo15.extraction.predict_depth', return_value=depth) as infer, \
                patch('demo15.extraction.CameraRegistration.update', return_value=camera), \
                patch('demo15.extraction.ground_mask', return_value=np.ones(image.shape[:2], dtype=bool)):
            rows, ref_tracks, _, reduced, excludes, grounds, _ = observe(source, {1: sequence})
            add_depth_features(rows, np.asarray(reduced), np.asarray(excludes), np.asarray(grounds))
            scene, _, _, reduced, excludes, grounds, _ = observe(source, {}, save_scene=store.save)
            ground, _ = prepare_depth_features(scene, np.asarray(reduced), np.asarray(excludes), np.asarray(grounds))
            sparse = [(frame if present else None, t, s) for (frame, t, s), present in zip(source, sequence)]
            _, got, *_ = observe(sparse, {1: sequence}, scene_at=lambda i: (scene[i], *store.read(i)))
            for row, fitted in zip(got[1], ground):
                apply_frame_depth(row, fitted)

        self.assertEqual(infer.call_count, 14)
        self.assertTrue(any(row['feet'] for row in ref_tracks[1]))
        self.assertEqual(got[1], ref_tracks[1])


if __name__ == '__main__':
    unittest.main()
