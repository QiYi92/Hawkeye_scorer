"""Exercise the pose-triggered Demo16 pipeline and single-athlete scoring."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from demo16.analysis import Landing
from demo16.events import LandingClip, PosePipeline
from demo16.output import clip_indices, landing_score
from demo16.review import ClipReviewer, match_athlete
from demo16.stream import VideoFrame
from demo17.landing import LandingEvent, View
from run_demo16 import parse_args

BOX = (10, 10, 30, 40)


def segment(path, first, last, *, discontinuity=False):
    return tuple(VideoFrame(path, i-first, i/10, 10., (64, 48), discontinuity and i == first, 'source_pts')
                 for i in range(first, last+1))


def pose_with(*events):
    by_time = {event.confirmed: event for event in events}
    pose = SimpleNamespace(track_epoch=1, observations=tuple(SimpleNamespace(track=key, box=BOX)
                                                              for key in {e.track for e in events}))
    pose.analyze = Mock(side_effect=lambda image, time, generation: View(
        state='confirmed' if time in by_time else 'searching', event=by_time.get(time)))
    return pose


class PosePipelineTests(unittest.TestCase):
    def setUp(self):
        images = patch('demo16.events.read_images', side_effect=lambda refs: (None for _ in refs))
        images.start()
        self.addCleanup(images.stop)

    def test_no_confirmed_landing_does_not_start_review(self):
        review, publish = Mock(), Mock()
        pipeline = PosePipeline(pose_with(), 15, review, publish, delete_sources=False)
        self.addCleanup(pipeline.abort)
        pipeline.consume(segment(Path('input.ts'), 0, 30, discontinuity=True))
        pipeline.finish()
        review.assert_not_called()
        publish.assert_not_called()

    def test_consecutive_events_are_sealed_once_and_keep_ingest_running(self):
        first = LandingEvent(3, .2, 1., 1.3, (18, 33))
        second = LandingEvent(4, 3., 4., 4.3, (23, 33))
        entered, release = Event(), Event()

        def review(clip, cancelled):
            entered.set()
            self.assertTrue(release.wait(5))
            return clip

        publish = Mock()
        pipeline = PosePipeline(pose_with(first, second), 15, review, publish, delete_sources=False)
        processing = []
        pipeline.on_queue = processing.append
        self.addCleanup(pipeline.abort)
        try:
            pipeline.consume(segment(Path('first.ts'), 0, 60, discontinuity=True))
            self.assertTrue(entered.wait(5))
            pipeline.consume(segment(Path('tail.ts'), 61, 90))
            self.assertEqual(pipeline.pose.analyze.call_count, 91)
            self.assertEqual(len(pipeline.jobs), 2)
        finally:
            release.set()
        pipeline.finish()
        self.assertEqual(processing, [1, 2, 1, 0])
        clips = [call.args[0] for call in publish.call_args_list]
        self.assertEqual([clip.event for clip in clips], [first, second])
        self.assertEqual([(clip.frames[0].time, clip.frames[-1].time) for clip in clips], [(.2, 5.5), (3., 8.5)])

    def test_disconnect_and_stop_truncate_confirmed_clips_and_pin_source(self):
        first = LandingEvent(3, 0., .4, .8, (18, 33))
        second = LandingEvent(4, 1.5, 2., 2.3, (23, 33))
        entered, release = Event(), Event()

        def review(clip, cancelled):
            entered.set()
            self.assertTrue(release.wait(5))
            self.assertTrue(all(frame.path.exists() for frame in clip.frames))
            return clip

        publish = Mock()
        with TemporaryDirectory() as directory:
            old, new = (Path(directory)/name for name in ('old.ts', 'new.ts'))
            old.touch()
            new.touch()
            pipeline = PosePipeline(pose_with(first, second), 15, review, publish, delete_sources=True)
            self.addCleanup(pipeline.abort)
            try:
                pipeline.consume(segment(old, 0, 14, discontinuity=True))
                pipeline.end_shot()
                self.assertTrue(entered.wait(5))
                pipeline.consume(segment(new, 15, 24, discontinuity=True))
                self.assertTrue(old.exists())
                self.assertTrue(new.exists())
            finally:
                release.set()
            pipeline.finish()
            self.assertFalse(old.exists())
            self.assertFalse(new.exists())
        clips = [call.args[0] for call in publish.call_args_list]
        self.assertEqual([(clip.frames[0].time, clip.frames[-1].time) for clip in clips], [(0., 1.4), (1.5, 2.4)])

    def test_long_visible_track_starts_at_oldest_retained_frame(self):
        event = LandingEvent(1, 0., 34., 34.3, (18, 33))
        publish = Mock()
        pipeline = PosePipeline(pose_with(event), 15, lambda clip, _: clip, publish, delete_sources=False)
        self.addCleanup(pipeline.abort)
        pipeline.consume(segment(Path('input.ts'), 0, 390, discontinuity=True))
        pipeline.finish()
        clip, = publish.call_args.args
        self.assertAlmostEqual(clip.frames[0].time, 4.3)
        self.assertAlmostEqual(clip.frames[-1].time, 38.5)


class ClipReviewTests(unittest.TestCase):
    def setUp(self):
        self.frames = segment(Path('input.ts'), 0, 60, discontinuity=True)
        self.event = LandingEvent(3, 0., .5, .8, (145, 100))
        self.clip = LandingClip(self.event, self.frames, dict.fromkeys(self.frames[:9], BOX))
        self.athlete = dict(candidate_id=1, bbox=list(BOX))
        self.bystander = dict(candidate_id=2, bbox=[32, 10, 52, 40])

    def test_match_requires_unique_track_and_evidence_near_contact(self):
        detections = [[self.athlete, self.bystander] for _ in self.frames]
        self.assertEqual(match_athlete(self.clip, detections), 1)
        self.assertIsNone(match_athlete(self.clip, [[self.athlete, dict(self.athlete, candidate_id=3)]
                                                    for _ in self.frames]))
        # Abundant matches elsewhere are insufficient without a contact anchor.
        clip = LandingClip(LandingEvent(3, 0., 2., 2.4, None), self.frames, self.clip.anchors)
        self.assertIsNone(match_athlete(clip, detections))

    def test_evidence_receives_one_track_and_coarse_landing_keeps_numeric_score(self):
        reviewer = ClipReviewer(Path('.'), 'cpu', Mock())
        reviewer.models = Mock()
        detections = [[self.athlete, self.bystander] for _ in self.frames]
        rows = [dict(frame_id=i, timestamp=frame.time, feet=[], target={}, camera_segment=0)
                for i, frame in enumerate(self.frames)]
        model = dict(status='fitted', homography=[[100, 0, 100], [0, 100, 100], [0, 0, 1]])
        with patch.object(reviewer, '_detect', return_value=detections), \
             patch('demo16.review.read_images', side_effect=lambda refs: (np.zeros((48, 64, 3)) for _ in refs)), \
             patch('demo16.review.observe_frames', return_value=(rows, {1: rows}, None, [], [], [], None)) as observe, \
             patch('demo16.review.add_depth_features'), \
             patch('demo16.review.estimate', return_value=dict(event=None)) as estimate, \
             patch('demo16.review.full_target', return_value=dict(ring_model=model)):
            landing = reviewer(self.clip, Event())
        self.assertEqual(observe.call_args.args[2], {1: [self.athlete] * len(self.frames)})
        self.assertEqual(estimate.call_args.kwargs['contact_window'], (0., 1.))
        _, score, status = landing_score(landing)
        self.assertEqual((score, status), (80, '待复核'))
        rows[5]['target'].clear()
        self.assertEqual(landing_score(landing), (None, None, '待复核'))
        selected = clip_indices(landing, .5)
        self.assertEqual((self.frames[selected[0]].time, self.frames[selected[-1]].time), (0., 4.5))

    def test_unresolved_identity_skips_shoe_inference_and_leaves_score_blank(self):
        reviewer = ClipReviewer(Path('.'), 'cpu', Mock())
        with patch.object(reviewer, '_detect', return_value=[[] for _ in self.frames]), \
             patch('demo16.review.observe_frames') as observe:
            landing = reviewer(self.clip, Event())
        self.assertEqual(landing_score(landing), (None, None, '待复核'))
        self.assertIsNone(landing.result['event']['point_px'])
        observe.assert_not_called()

    def test_entry_defaults_to_pose_and_legacy_parameters_still_select_legacy(self):
        self.assertEqual(parse_args([]).pipeline, 'pose')
        self.assertEqual(parse_args(['--analysis-mode', 'optimized']).pipeline, 'legacy')
        self.assertEqual(parse_args(['--pipeline', 'legacy']).pipeline, 'legacy')


if __name__ == '__main__':
    unittest.main()
