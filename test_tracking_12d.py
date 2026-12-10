"""[12D-OBB] Deterministic numerical/integration tests; no video/model downloads.

Run: python -m unittest test_tracking_12d -v
"""
import os
from pathlib import Path
import unittest
from types import SimpleNamespace

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent / ".tmp-ultralytics-config"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT, BOTrack, BOTrackXYWHCS
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.utils.kalman_filter_xywhcs import KalmanFilterXYWHCS


class Detections:
    def __init__(self, boxes=(), scores=None):
        self.xywhr = np.asarray(boxes, dtype=float).reshape(-1, 5)
        self.conf = np.full(len(self.xywhr), .95) if scores is None else np.asarray(scores)
        self.cls = np.zeros(len(self.xywhr))

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return Detections(self.xywhr[index], self.conf[index])


def tracker(model="xywhcs"):
    return BOTSORT(SimpleNamespace(obb_state_model=model, track_high_thresh=.7,
        track_low_thresh=.3, new_track_thresh=.7, track_buffer=120, match_thresh=.6,
        fuse_score=True, proximity_thresh=.5, appearance_thresh=.5,
        with_reid=False, model=None, gmc_method="none"))


def box(angle, x=100):
    return [x, 100, 80, 30, np.deg2rad(angle)]


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.kf = KalmanFilterXYWHCS()

    def check_state(self, m, p):
        self.assertEqual(m.shape, (12,))
        self.assertTrue(np.isfinite(m).all() and np.isfinite(p).all())
        self.assertAlmostEqual(np.linalg.norm(m[4:6]), 1, places=10)
        self.assertAlmostEqual(m[4:6] @ m[10:12], 0, places=10)
        np.testing.assert_allclose(p, p.T, atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(p).min(), -1e-9)

    def test_constraint_jacobian_finite_difference(self):
        m = np.arange(12, dtype=float) / 10
        m[4:6], m[10:12] = [1.2, -.7], [.08, .11]
        out, jac = self.kf.constraint_map(m)
        numerical = np.zeros((12, 12))
        for i in range(12):
            e = np.eye(12)[i] * 1e-6
            numerical[:, i] = (self.kf.constraint_map(m + e)[0] - self.kf.constraint_map(m - e)[0]) / 2e-6
        np.testing.assert_allclose(jac, numerical, atol=2e-9)
        rng = np.random.default_rng(1)
        a = rng.normal(size=(12, 12)); p = a @ a.T
        actual, covariance = self.kf.constrain(m, p)
        np.testing.assert_allclose(covariance, numerical @ p @ numerical.T, atol=1e-7)
        self.check_state(actual, covariance)

    def test_equivalent_angles_update_and_gate_identically(self):
        m, p = self.kf.initiate(self.kf.encode(box(89)))
        z1, z2 = self.kf.encode(box(-89)), self.kf.encode(box(91))
        a, pa = self.kf.update(m, p, z1)
        b, pb = self.kf.update(m, p, z2)
        np.testing.assert_allclose(a, b, atol=1e-10)
        np.testing.assert_allclose(pa, pb, atol=1e-10)
        d = self.kf.gating_distance(m, p, [z1, z2])
        self.assertAlmostEqual(d[0], d[1], places=10)
        self.check_state(a, pa)

    def test_long_sequence_and_missing_40_frames(self):
        m, p = self.kf.initiate(self.kf.encode(box(80)))
        for frame in range(1, 180):
            m, p = self.kf.predict(m, p)
            if not 60 <= frame < 100:
                angle = (80 + .4 * frame + 90) % 180 - 90
                m, p = self.kf.update(m, p, self.kf.encode(box(angle, 100 + frame)))
            self.check_state(m, p)
        final_angle = np.rad2deg(.5 * np.arctan2(m[5], m[4]))
        self.assertLess(abs((final_angle - (80 + .4 * 179) + 90) % 180 - 90), 3)

    def test_degenerate_direction_uses_fallback(self):
        fallback, p = self.kf.initiate(self.kf.encode(box(30)))
        m = fallback.copy(); m[4:6] = 0; m[10:12] = 10
        m, p = self.kf.constrain(m, p, fallback)
        np.testing.assert_allclose(m[4:6], fallback[4:6])
        np.testing.assert_allclose(m[10:12], 0)
        self.check_state(m, p)

    def test_rejects_old_measurement_dimensions(self):
        for n in (4, 5):
            with self.assertRaises(ValueError):
                self.kf.initiate(np.ones(n))

    def test_batch_matches_scalar(self):
        states = [self.kf.initiate(self.kf.encode(box(a))) for a in (-89, 0, 89)]
        means, covs = self.kf.multi_predict(np.stack([m for m,p in states]), np.stack([p for m,p in states]))
        for i, (m,p) in enumerate(states):
            mm, pp = self.kf.predict(m,p)
            np.testing.assert_allclose(means[i], mm)
            np.testing.assert_allclose(covs[i], pp)


class TrackingTests(unittest.TestCase):
    def test_boundary_continuous_output_and_lost_replay(self):
        bot = tracker(); angles = []; tid = None
        for frame, a in enumerate([87,88,89,90,91,92,93,94], 1):
            rows = bot.update(Detections([box((a+90)%180-90)]))
            self.assertEqual(len(rows), 1)
            tid = int(rows[0,5]) if tid is None else tid
            self.assertEqual(int(rows[0,5]), tid)
            angles.append(np.rad2deg(rows[0,4]))
        self.assertLess(np.max(np.abs(np.diff(angles))), 5)
        tr = bot.tracked_stracks[0]
        self.assertEqual(tr.mean.shape, (12,))
        before = tr.angle
        for _ in range(20):
            self.assertEqual(len(bot.update(Detections())), 0)
        self.assertEqual(bot.frame_id, 28)
        self.assertEqual(tr.state, TrackState.Lost)
        self.assertGreater(abs(tr.angle-before), np.deg2rad(1))
        angle = np.rad2deg(tr.angle)
        rows = bot.update(Detections([box(angle)]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows[0,5]), tid)
        self.assertEqual(bot.tracked_stracks[0].mean.shape, (12,))
        self.assertTrue(np.isfinite(bot.tracked_stracks[0].covariance).all())

    def test_long_edge_equivalence(self):
        a = BOTrackXYWHCS(np.r_[box(20),0], .9, 0)
        b = BOTrackXYWHCS(np.array([100,100,30,80,np.deg2rad(-70),0]), .9, 0)
        np.testing.assert_allclose(a.convert_coords(a.tlwh), b.convert_coords(b.tlwh), atol=1e-10)

    def test_lost_preserves_center_and_orientation_rate(self):
        tr = BOTrackXYWHCS(np.r_[box(0),0], .9, 0)
        tr.activate(KalmanFilterXYWHCS(), 1)
        tr.mean[6:12] = [2,3,4,5,0,.1]
        tr.mark_lost(); tr.predict()
        np.testing.assert_allclose(tr.mean[:4], [102,103,80,30])
        self.assertGreater(tr.angle, 0)

    def test_similarity_gmc_direction_and_size(self):
        tr = BOTrackXYWHCS(np.r_[box(80),0], .9, 0)
        tr.activate(KalmanFilterXYWHCS(), 1)
        phi = np.deg2rad(20); c,s = np.cos(phi), np.sin(phi)
        h = np.array([[2*c,-2*s,10],[2*s,2*c,20]])
        BOTrack.multi_gmc([tr], h)
        self.assertAlmostEqual(np.rad2deg(tr.angle),100, places=5)  # STrack input angle is float32.
        np.testing.assert_allclose(tr.mean[2:4], [160,60])
        np.testing.assert_allclose(tr.mean[:2], h[:,:2] @ [100,100] + h[:,2])

    def test_eight_dimensional_baseline_remains_available(self):
        bot=tracker('xywh')
        rows=bot.update(Detections([box(10)]))
        self.assertEqual(len(rows),1)
        self.assertEqual(bot.tracked_stracks[0].mean.shape,(8,))
        self.assertEqual(type(bot.tracked_stracks[0]),BOTrack)
        bot.update(Detections())
        self.assertEqual(len(bot.lost_stracks),1)

    def test_edge_exit_uses_actual_velocity_indices(self):
        bot=tracker(); tr=BOTrackXYWHCS(np.r_[box(0,10),0],.9,0)
        tr.activate(bot.kalman_filter,1)
        tr.mean[6:8]=[-2,0]; tr._cache_last_observed()
        bot.frame_shape=(1000,1000)
        self.assertTrue(bot._is_exiting_frame(tr))
        tr.mean[6:8]=[2,0]; tr._cache_last_observed()
        self.assertFalse(bot._is_exiting_frame(tr))

    def test_low_confidence_update_keeps_original_detection_index(self):
        bot = tracker()
        bot.update(Detections([box(89)]))
        ds = Detections([box(0, 1000), box(-89)], [.1, .5])
        rows = bot.update(ds)
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows[0, -1]), 1)
        self.assertGreater(np.rad2deg(rows[0,4]), 89)

    def test_reid_recovery_replays_twelve_dimensional_state(self):
        bot = tracker()
        feat = np.array([1., 0., 0.])
        tr = BOTrackXYWHCS(np.r_[box(89,300),0],.95,0,feat)
        tr.activate(bot.kalman_filter,1)
        tr.mark_lost()
        detection = BOTrackXYWHCS(np.r_[box(-89,400),0],.95,0,feat)
        bot.args.with_reid = True
        bot.encoder = object()  # Already encoded observations: no model/download.
        bot.frame_id = 41
        recovered = []
        left, right = bot._post_first_association([tr],[detection],[0],[0],[],recovered)
        self.assertEqual((left,right),([],[]))
        self.assertEqual(recovered,[tr])
        self.assertEqual(tr.mean.shape,(12,))
        self.assertTrue(np.isfinite(tr.covariance).all())
        self.assertLess(abs(np.rad2deg(tr.angle)-91),3)

    def test_reset_keeps_selected_filter(self):
        bot=tracker()
        bot.update(Detections([box(10)]))
        bot.reset()
        self.assertEqual(bot.frame_id,0)
        self.assertIsInstance(bot.kalman_filter,KalmanFilterXYWHCS)
        self.assertEqual(len(bot.tracked_stracks),0)


if __name__ == '__main__':
    unittest.main()
