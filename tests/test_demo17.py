"""Exercise the landing gate and frame identity without camera/model dependencies."""
from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from demo17.landing import LandingTracker, Observation, View, motion
from demo17.stream import Feed, Frame, Preview, StreamClock, analyze, capture, select_preview


def person(track, x, foot_y, *, airborne=False, seated=False, side='left', body_y=None):
    feet = frozenset([side]) if side else frozenset()
    return Observation(track, (int(x), 30, int(x)+45, 150),
                       (x, body_y if body_y is not None else foot_y-40), 100,
                       {foot: (x, foot_y) for foot in feet},
                       frozenset() if airborne else feet,
                       feet if airborne else frozenset(), feet if seated else frozenset())


def landing_frames(track=1, *, seated=False):
    for index in range(12):
        airborne = index < 6
        x = 35+16*min(index, 6) if seated else 45+4*min(index, 6)
        y = 146-8*max(0, 6-index)
        yield person(track, x, y, airborne=airborne and not seated, seated=airborne and seated)


class Demo17Landings(unittest.TestCase):
    def test_constant_descent_and_second_landing(self):
        tracker = LandingTracker()
        states = []
        for index, athlete in enumerate([*landing_frames(), *landing_frames(2, seated=True)]):
            bystander = person(9, 60+index*4, 144+(index % 4)*2, body_y=102)
            states.append(tracker.update(index/10, [bystander, athlete]))
        self.assertEqual(states[-1].count, 2)
        events = [view.event for view in states if view.event is not None]
        self.assertEqual([event.track for event in events], [1, 2])
        self.assertEqual([event.first_seen for event in events], [0., 1.2])
        self.assertTrue(all(event.contact < event.confirmed for event in events))
        self.assertIn('approach', [view.state for view in states])
        self.assertIn('pending', [view.state for view in states])
        self.assertTrue(all(view.box is None or view.box != (60+i*4, 30, 105+i*4, 150)
                            for i, view in enumerate(states)))

    def test_walking_crouching_and_lifting_feet_do_not_establish_approach(self):
        tracker = LandingTracker()
        for index in range(40):
            # Both walking steps and a torso drop are projected onto the ground.
            sample = person(1, index*5, 144-(index % 5)*4, body_y=90+min(index, 15)*3)
            view = tracker.update(index*.1, [sample])
            self.assertEqual(view, View())

    def test_continuing_descent_over_projected_grass_is_not_confirmed(self):
        tracker = LandingTracker()
        for i in range(15):
            view = tracker.update(i/10, [person(1, 30+i*15, 40+i*9, airborne=i < 6)])
        self.assertEqual(view.count, 0)

    def test_paired_ankles_descend_together_over_distant_grass(self):
        tracker = LandingTracker()
        for i in range(14):
            x, y = 30+12*min(i, 7), 65+9*min(i, 7)
            obs = Observation(1, (x, 30, x+40, 145), (x, y-40), 100,
                              {'left': (x, y), 'right': (x+5, y+2)},
                              frozenset(('left', 'right')))
            view = tracker.update(i/10, [obs])
        self.assertEqual(view.count, 1)

    def test_missing_ground_reference_prevents_confirmation(self):
        tracker = LandingTracker()
        for i, obs in enumerate(landing_frames(seated=True)):
            no_ground = Observation(obs.track, obs.box, obs.body, obs.height,
                                    obs.ankles, seated=obs.seated)
            view = tracker.update(i/10, [no_ground])
        self.assertEqual(view.count, 0)

    def test_ankle_evidence_cannot_switch_sides(self):
        tracker = LandingTracker()
        for i, sample in enumerate(landing_frames()):
            if i >= 6:
                sample = person(1, 68, 146, side='right')
            view = tracker.update(i/10, [sample])
        self.assertEqual(view.count, 0)

    def test_gap_and_reset_remove_pending_evidence_but_preserve_count(self):
        tracker = LandingTracker()
        for i, sample in enumerate(landing_frames()):
            tracker.update(i/10, [sample])
        self.assertEqual(tracker.count, 1)
        for i, sample in enumerate(landing_frames(2)):
            if i == 7:
                break
            tracker.update(2+i/10, [sample])
        self.assertEqual(tracker.active, 2)
        tracker.update(3.3, [person(2, 70, 146)])
        self.assertIsNone(tracker.active)
        tracker.reset()
        self.assertEqual(tracker.update(0, [person(1, 70, 146)]), View(1))

    def test_fit_uses_nonuniform_source_timestamps(self):
        times = [3., 3.08, 3.21, 3.33, 3.52]
        samples = [(t, (0., 100*(.9*(t-3)+.5*1.2*(t-3)**2))) for t in times]
        self.assertAlmostEqual(motion(samples, 100)[2], 1.2)


class Demo17Preview(unittest.TestCase):
    def test_when_busy_the_worker_takes_the_latest_source_frame(self):
        feed, stop = Feed(), Event()
        image = np.zeros((4, 8, 3), np.uint8)
        initial = Frame(image, 1, 0, .0, 2.)
        feed.publish(initial, 'live')
        results = []

        class Model:
            def analyze(self, frame, timestamp, generation):
                if timestamp == .0:
                    feed.publish(Frame(image, 1, 1, .07, 2.07), 'live')
                    feed.publish(Frame(image, 1, 2, .14, 2.14), 'live')
                return View()

        def publish(result):
            results.append(result.frame.sequence)
            if len(results) == 2:
                stop.set()

        analyze(feed, stop, Model(), publish, fps=15)
        self.assertEqual(results, [0, 2])

    def test_reconnect_releases_capture_and_publishes_a_new_generation(self):
        image = np.zeros((4, 8, 3), np.uint8)
        cameras = [Mock(), Mock()]
        for camera in cameras:
            camera.get.return_value = 30.
            camera.read.side_effect = [(True, image), (False, None)]
        feed, stop = Feed(), Event()
        published = []
        original_publish = feed.publish

        def publish(frame, status):
            original_publish(frame, status)
            published.append((status, frame.generation if frame else None))
            if frame is not None and frame.generation == 2:
                stop.set()

        feed.publish = publish
        with patch('demo17.stream.cv2.VideoCapture', side_effect=cameras), patch.object(stop, 'wait'):
            capture(feed, stop, 'rtsp://localhost/test')
        self.assertEqual(published[:3], [('live', 1), ('reconnecting', None), ('live', 2)])
        for camera in cameras:
            camera.release.assert_called_once()

    def test_clock_falls_back_to_receipt_time_and_marks_backward_pts(self):
        clock = StreamClock()
        self.assertEqual(clock.advance(0., 50.), 0.)
        self.assertAlmostEqual(clock.advance(0., 50.1), .1)
        self.assertAlmostEqual(clock.advance(.1, 50.12), .2)
        self.assertAlmostEqual(clock.advance(.08, 50.13), 1.2)

    def test_detection_and_image_remain_paired_and_expire(self):
        image = np.zeros((4, 8, 3), np.uint8)
        analyzed = Frame(image, 1, 1, .05, 20.)
        latest = Frame(image.copy(), 1, 2, .08, 20.03)
        result = Preview(analyzed, View(1, 'confirmed', (0, 0, 4, 4)))
        self.assertIs(select_preview(latest, result, 20.2).frame, analyzed)
        self.assertIsNone(select_preview(latest, result, 20.31))
        self.assertIsNone(select_preview(None, result, 20.2))
        self.assertIsNone(select_preview(Frame(image, 2, 3, 0., 20.1), result, 20.2))
