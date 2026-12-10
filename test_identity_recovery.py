import unittest
from types import SimpleNamespace
from collections import deque
import numpy as np
from ultralytics.trackers.bot_sort import BOTrack,BOTSORT
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.identity_recovery import RecoveryBOTSORT

def args():
    return SimpleNamespace(obb_state_model='xywh',track_high_thresh=.7,track_low_thresh=.3,
        new_track_thresh=.7,track_buffer=120,match_thresh=.6,fuse_score=True,
        proximity_thresh=.5,appearance_thresh=.5,with_reid=False,model=None,gmc_method='none')

class Results:
    def __init__(self,rows):
        a=np.asarray(rows,dtype=np.float32).reshape(-1,7)
        self.xywhr=a[:,:5];self.conf=a[:,5];self.cls=a[:,6]
    def __len__(self):return len(self.conf)
    def __getitem__(self,index):
        return Results(np.column_stack((self.xywhr[index],self.conf[index],self.cls[index])))

class RecoveryTests(unittest.TestCase):
    def make(self):
        encoder=lambda crops:np.tile([1.,0.],(len(crops),1))
        t=RecoveryBOTSORT(args(),np.ones((600,600),np.uint8),encoder)
        t.policy.entry_boundary_px=60.  # Existing tests exercise the historical 60px policy.
        t.current_image=np.zeros((600,600,3),np.uint8)
        return t

    def old(self,tracker,x=300):
        t=BOTrack(np.array([x,300,80,40,0,0.]),.9,0)
        t.activate(tracker.kalman_filter,1);t.mark_lost()
        tracker.galleries[t.track_id]=deque([dict(frame=1,crop=np.zeros((256,128,3),np.uint8),feature=np.array([1.,0.]))])
        return t

    def test_normal_cost_and_hooks_unchanged(self):
        for method in ['get_dists','_first_association','_second_association','_unconfirmed_association','_post_first_association']:
            self.assertIs(getattr(RecoveryBOTSORT,method),getattr(BOTSORT,method))

    def test_custom_entry_requires_designated_region_and_roi(self):
        tracker=self.make();tracker.policy.entry_boundary_px=80
        tracker.policy.custom_entry_regions=({'id':'X','points':[[280,250],[280,350]]},)
        self.assertTrue(tracker.in_entry_portal([350,300]))
        self.assertFalse(tracker.in_entry_portal([361,300]))
        self.assertFalse(tracker.in_entry_portal([280,450]))
        tracker.roi_mask[300,350]=0
        self.assertFalse(tracker.in_entry_portal([350,300]))

    def test_custom_entry_birth_skips_reid_and_has_low_score_memory(self):
        tracker=self.make();tracker.frame_id=20;tracker.policy.entry_boundary_px=80
        tracker.policy.custom_entry_regions=({'id':'X','points':[[280,250],[280,350]]},)
        def forbidden(crops):raise AssertionError('Authorized entry must not use ReID')
        tracker.recovery_encoder=forbidden
        for x,score in [(345,.5),(355,.6),(370,.9),(385,.9)]:
            output=tracker.update(Results([[x,300,80,40,0,score,0]]))
        self.assertEqual(len(output),1)
        self.assertTrue(any(e['type']=='entry_memory_birth' for e in tracker.events))

    def test_exit_only_region_does_not_authorize_entry(self):
        tracker=self.make();tracker.frame_id=20
        tracker.policy.custom_exit_regions=({'id':'X','points':[[280,250],[280,350]]},)
        self.assertFalse(tracker.in_entry_portal([290,300]))

    def test_no_overlap_rejects_perfect_reid_before_encoding(self):
        for dormant in [False,True]:
            with self.subTest(dormant=dormant):
                tracker=self.make();tracker.frame_id=20;old=self.old(tracker,200)
                if dormant:tracker.dormant[old.track_id]=old
                else:tracker.lost_stracks=[old]
                def forbidden(crops):raise AssertionError('IoU gate must run before ReID')
                tracker.recovery_encoder=forbidden
                det=BOTrack(np.array([400,300,80,40,0,0.]),.9,0)
                restored=[];tracker._init_new_tracks([0],[det],[],restored)
                self.assertFalse(restored)
                self.assertTrue(any(e['type']=='recovery_iou_rejected' for e in tracker.events))

    def test_dormant_iou_uses_last_observation(self):
        tracker=self.make();tracker.frame_id=130;old=self.old(tracker,300)
        old.mean=old.mean.copy();old.mean[0]=500
        tracker.dormant[old.track_id]=old
        det=BOTrack(np.array([310,300,80,40,0,0.]),.9,0)
        restored=[];tracker._init_new_tracks([0],[det],[],restored)
        self.assertEqual(restored[0].track_id,old.track_id)
        event=next(e for e in tracker.events if e['type']=='recovered')
        self.assertGreaterEqual(event['iou'],tracker.policy.min_recovery_iou)

    def test_iou_rejected_best_appearance_does_not_hide_valid_candidate(self):
        tracker=self.make();tracker.frame_id=20
        far=self.old(tracker,120);near=self.old(tracker,300)
        tracker.lost_stracks=[far,near]
        det=BOTrack(np.array([305,300,80,40,0,0.]),.9,0)
        restored=[];tracker._init_new_tracks([0],[det],[],restored)
        self.assertEqual(restored[0].track_id,near.track_id)

    def test_custom_internal_exit_requires_outward_motion(self):
        tracker=self.make();tracker.roi_mask[:,:280]=0
        tracker.policy.custom_exit_regions=({'id':'X','points':[[280,250],[280,350]]},)
        old=self.old(tracker,290);old.last_observed_mean[4]=-2
        self.assertTrue(tracker.exiting(old))
        self.assertFalse(tracker.in_entry_portal([290,300]))
        old.last_observed_mean[4]=2
        self.assertFalse(tracker.exiting(old))
        old.last_observed_mean[4]=0;old.last_observed_mean[5]=2
        self.assertFalse(tracker.exiting(old))

    def test_custom_exit_cannot_restore_or_archive(self):
        tracker=self.make();tracker.roi_mask[:,:280]=0
        tracker.policy.custom_exit_regions=({'id':'X','points':[[280,250],[280,350]]},)
        old=self.old(tracker,290);old.last_observed_mean[4]=-2
        tracker.frame_id=130;tracker.lost_stracks=[old]
        det=BOTrack(np.array([300,300,80,40,0,0.]),.9,0);new=[];restored=[]
        tracker._init_new_tracks([0],[det],new,restored)
        self.assertFalse(restored)
        removed=[];tracker._remove_stale_lost(removed)
        self.assertEqual(removed,[old]);self.assertFalse(tracker.dormant)

    def test_undesignated_internal_roi_edge_still_not_exit(self):
        tracker=self.make();tracker.roi_mask[:,:280]=0
        tracker.policy.custom_exit_regions=({'id':'X','points':[[280,10],[280,30]]},)
        old=self.old(tracker,290);old.last_observed_mean[4]=-2
        self.assertFalse(tracker.exiting(old))

    def test_custom_exit_confirmation_persists_after_lost(self):
        tracker=self.make();tracker.roi_mask[:,:280]=0
        tracker.policy.custom_exit_regions=({'id':'X','points':[[280,250],[280,350]]},)
        old=self.old(tracker,290);old.last_observed_mean[4]=-2
        tracker.frame_id=20;tracker.lost_stracks=[old]
        tracker.update(Results([]))
        self.assertEqual(tracker.confirmed_custom_exits[old.track_id],'X')
        old.last_observed_mean[0]=450
        self.assertTrue(tracker.exiting(old))
        self.assertEqual(sum(e['type']=='custom_exit_confirmed' for e in tracker.events),1)

    def test_entry80_keeps_exit60(self):
        tracker=self.make();tracker.policy.entry_boundary_px=80.;tracker.frame_id=20
        self.assertTrue(tracker.in_entry_portal([75,300]))
        self.assertFalse(tracker.in_portal([75,300]))
        self.assertFalse(tracker.in_entry_portal([81,300]))
        old=self.old(tracker,75);old.last_observed_mean[4]=-10
        self.assertFalse(tracker.exiting(old))
        old.last_observed_mean[0]=55
        self.assertTrue(tracker.exiting(old))
        tracker._update_entry_memory(Results([[65,300,60,40,0,.4,0]]))
        self.assertTrue(tracker.entry_seeds)
        det=BOTrack(np.array([75,300,60,40,0,0.]),.8,0);new=[]
        tracker._init_new_tracks([0],[det],new,[])
        self.assertEqual(len(new),1)

    def test_archive_and_restore_old_id(self):
        tracker=self.make();old=self.old(tracker);tid=old.track_id
        tracker.frame_id=130;tracker.lost_stracks=[old];removed=[]
        tracker._remove_stale_lost(removed)
        self.assertIn(tid,tracker.dormant);self.assertEqual(removed,[]);self.assertEqual(tracker.lost_stracks,[])
        det=BOTrack(np.array([310,300,80,40,0,0.]),.9,0);restored=[]
        tracker._init_new_tracks([0],[det],[],restored)
        self.assertEqual(restored[0].track_id,tid);self.assertNotIn(tid,tracker.dormant)
        self.assertEqual(restored[0].state,TrackState.Tracked)
        np.testing.assert_allclose(restored[0].mean[:2],[310,300])

    def test_ambiguous_identity_not_forced(self):
        tracker=self.make();tracker.frame_id=20
        tracker.lost_stracks=[self.old(tracker,290),self.old(tracker,310)]
        det=BOTrack(np.array([300,300,80,40,0,0.]),.9,0);new=[];restored=[]
        tracker._init_new_tracks([0],[det],new,restored)
        self.assertEqual(new,[]);self.assertEqual(restored,[])
        self.assertEqual(tracker.events[-1]['type'],'internal_deferred')

    def test_outward_exit_not_archived(self):
        tracker=self.make();old=self.old(tracker,5);old.last_observed_mean[4]=-2
        tracker.frame_id=130;tracker.lost_stracks=[old];removed=[]
        tracker._remove_stale_lost(removed)
        self.assertEqual(removed,[old]);self.assertFalse(tracker.dormant)

    def test_short_only_expires_without_archiving(self):
        tracker=self.make();tracker.policy.retain_dormant=False
        old=self.old(tracker);tracker.frame_id=130;tracker.lost_stracks=[old];removed=[]
        tracker._remove_stale_lost(removed)
        self.assertEqual(removed,[old]);self.assertFalse(tracker.dormant)
        self.assertNotIn(old.track_id,tracker.galleries)

    def test_entry_creates_id_without_reid(self):
        tracker=self.make();tracker.frame_id=20
        def forbidden(crops):raise AssertionError('Appearance must not run on ordinary entry')
        tracker.recovery_encoder=forbidden
        det=BOTrack(np.array([10,300,80,40,0,0.]),.9,0);new=[]
        tracker._init_new_tracks([0],[det],new,[])
        self.assertEqual(len(new),1)

    def test_internal_birth_allowed_through_frame10_only(self):
        for frame,expected in [(6,1),(10,1),(11,0)]:
            with self.subTest(frame=frame):
                tracker=self.make();tracker.frame_id=frame
                det=BOTrack(np.array([300,300,80,40,0,0.]),.9,0)
                new=[];tracker._init_new_tracks([0],[det],new,[])
                self.assertEqual(len(new),expected)
                if not expected:
                    self.assertEqual(tracker.events[-1]['type'],'internal_deferred')

    def test_internal_roi_edge_recovers_instead_of_birth(self):
        tracker=self.make();tracker.roi_mask[:,:280]=0
        tracker.frame_id=20;old=self.old(tracker,290)
        tracker.lost_stracks=[old]
        self.assertFalse(tracker.in_portal([290,300]))
        det=BOTrack(np.array([290,300,80,40,0,0.]),.9,0)
        new=[];restored=[];tracker._init_new_tracks([0],[det],new,restored)
        self.assertEqual(new,[]);self.assertEqual(restored[0].track_id,old.track_id)
        self.assertTrue(any(e['type']=='candidate' for e in tracker.events))

    def test_crossing_internal_roi_edge_is_not_exit(self):
        tracker=self.make();tracker.roi_mask[:,:280]=0
        old=self.old(tracker,290);old.last_observed_mean[4]=-2
        tracker.frame_id=130;tracker.lost_stracks=[old];removed=[]
        self.assertFalse(tracker.exiting(old))
        tracker._remove_stale_lost(removed)
        self.assertIn(old.track_id,tracker.dormant);self.assertEqual(removed,[])

    def test_image_edge_portal_requires_roi_and_outward_motion(self):
        tracker=self.make()
        for point in ([10,300],[590,300],[300,10],[300,590]):
            self.assertTrue(tracker.in_portal(point))
        tracker.roi_mask[300,10]=0
        self.assertFalse(tracker.in_portal([10,300]))
        self.assertFalse(tracker.in_portal([-.1,300]))
        old=self.old(tracker,5);old.last_observed_mean[4]=2
        self.assertFalse(tracker.exiting(old))

    def test_low_score_entry_can_initialize_after_leaving_portal(self):
        tracker=self.make();tracker.frame_id=20
        def forbidden(crops):raise AssertionError('Entry must not invoke ReID')
        tracker.recovery_encoder=forbidden
        def step(x,score):return tracker.update(Results([[x,300,80,40,0,score,0]]))
        self.assertEqual(len(step(50,.5)),0)
        self.assertEqual(len(step(65,.6)),0)
        self.assertEqual(len(step(75,.9)),0)  # tentative, original confirmation unchanged
        self.assertEqual(len(step(85,.9)),1)
        self.assertFalse(tracker.entry_seeds)
        self.assertTrue(any(e['type']=='entry_memory_birth' for e in tracker.events))

    def test_entry_permission_survives_failed_tentative_confirmation(self):
        tracker=self.make();tracker.frame_id=20
        for x,score in [(40,.8),(50,.5),(65,.6),(75,.9),(85,.9)]:
            output=tracker.update(Results([[x,300,80,40,0,score,0]]))
        self.assertEqual(len(output),1)

    def test_entry_memory_expires_and_does_not_allow_unseen_internal_birth(self):
        tracker=self.make();tracker.frame_id=20
        tracker.update(Results([[50,300,80,40,0,.5,0]]))
        for _ in range(11):tracker.update(Results([]))
        tracker.update(Results([[75,300,80,40,0,.9,0]]))
        self.assertFalse(tracker.tracked_stracks)
        self.assertEqual(tracker.events[-1]['type'],'internal_deferred')

    def test_ambiguous_entry_memory_does_not_authorize_two_vehicles(self):
        tracker=self.make();tracker.frame_id=20
        tracker.update(Results([[55,300,80,40,0,.5,0]]))
        tracker.update(Results([[65,295,80,40,0,.9,0],[65,305,80,40,0,.9,0]]))
        self.assertFalse(tracker.tracked_stracks)
        self.assertEqual(sum(e['type']=='internal_deferred' for e in tracker.events),2)

    def test_entry_memory_can_be_disabled(self):
        tracker=self.make();tracker.frame_id=20;tracker.policy.entry_memory=False
        tracker.update(Results([[50,300,80,40,0,.5,0]]))
        tracker.update(Results([[65,300,80,40,0,.9,0]]))
        self.assertFalse(tracker.tracked_stracks)

if __name__=='__main__':unittest.main()
