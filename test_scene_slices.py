import os
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).parent/'.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
from mixed_slice.core import detection,save
from mixed_slice.roi import ROI
from scene_slice.policy import windows,covered_scope,plans,samples,frame_report,metrics,choose,pareto

Q={'match_iou':.5,'min_reference_recovery':.99,'min_iou_median':.8,'min_iou_p10':.7,'min_reference_instances':1,'min_local_reference_instances':2}


class SceneTests(unittest.TestCase):
    def test_final_ratio_candidates(self):
        from mixed_slice.core import read
        from scene_slices import check
        cfg=read(Path(__file__).parent/'scene_slices_config.json')
        check(cfg)
        e=SimpleNamespace(width=5120,height=2700,roi=None,cfg=cfg)
        candidates,_=plans(e)
        actual=set()
        for p in candidates:
            actual.add((p['length'],p['overlap_px']))
            actual.update((a['length'],a['overlap_px']) for a in p['aliases'])
        expected={(size,round(size*ratio)) for size in [640,800,960,1120,1280,1440,1600,1760]
                  for ratio in [.15,.20,.25]}
        self.assertEqual(actual,expected)
        self.assertEqual(len(actual),24)
        self.assertNotIn('min_target_linear_scale',cfg['constraints'])

    def test_minimum_target_pixel_scale(self):
        e=SimpleNamespace(width=2000,height=1000,roi=None,cfg={
            'reference':{'size':640,'overlap_ratio':.25},
            'constraints':{'min_target_linear_scale':1.0},
            'candidates':{'sizes':[320,640,960,1280,1600],'overlap_pixels':[160]},
            'dual_scale_baseline':[{'size':960,'overlap_px':240}]})
        p,_=plans(e)
        self.assertEqual({v['length'] for v in p},{320,640})
        self.assertTrue(all(v['target_linear_scale_relative_to_reference']>=1 for v in p))
        e.cfg['constraints']['min_target_linear_scale']=.5
        p,_=plans(e)
        self.assertEqual({v['length'] for v in p},{320,640,960,1280})

    def test_strict_iou_and_required_overlap(self):
        from scene_slices import check
        from mixed_slice.core import read
        import copy
        cfg=read(Path(__file__).parent/'scene_slices_config.json')
        check(cfg)
        invalid=copy.deepcopy(cfg);invalid['candidates']['overlap_mode']='manual';invalid['candidates']['overlap_pixels']=[0]
        with self.assertRaises(ValueError):check(invalid)
        a=detection([50,50,40,20,0],0,.9,[])
        b=detection([56,50,40,20,0],0,.9,[])
        self.assertEqual(frame_report([a],[b],Q)['matched'],1)
        strict={**Q,'match_iou':.8,'match_iou_strict':True}
        self.assertEqual(frame_report([a],[b],strict)['matched'],0)
        with patch('scene_slice.policy.compare',return_value={}) as compare_mock:
            frame_report([],[],strict)
            self.assertGreater(compare_mock.call_args.args[2]['match_iou'],.8)

    def test_reference_geometry_overlap(self):
        from scene_slice.policy import infer_overlaps
        small=detection([200,200,40,20,0],0,.9,[])
        large=detection([200,200,180,30,0],1,.9,[])
        g={'quantiles':[.9,1.0],'context_ratio':.1,'alignment_px':8}
        derived=infer_overlaps([small]*100+[large],g)
        self.assertEqual(derived['overlap_pixels'],[216])
        diagonal=detection([200,200,180,30,np.pi/4],1,.9,[])
        self.assertLess(infer_overlaps([diagonal],g)['overlap_pixels'][0],216)
        self.assertEqual(infer_overlaps([],g)['overlap_pixels'],[])

    def test_overlap_derivation_uses_calibration_only_and_resumes(self):
        from scene_slice.experiment import setup
        from mixed_slice.core import read
        with tempfile.TemporaryDirectory() as tmp:
            cfg=read(Path(__file__).parent/'scene_slices_config.json')
            cfg['candidates']['overlap_mode']='reference_geometry'
            e=SimpleNamespace(out=Path(tmp),cfg=cfg,count=100,fps=30,width=700,height=700,roi=None,run_token='test',frame=lambda i:None)
            save(e.out/'samples.json',{'calibration':[1,2],'validation':[90]})
            d=detection([200,200,100,30,0],0,.9,[])
            with patch('scene_slice.experiment.reference',return_value=[d]) as ref:
                setup(e)
                self.assertEqual([call.args[1] for call in ref.call_args_list],[1,2])
            with patch('scene_slice.experiment.reference',side_effect=AssertionError('must reuse frozen derivation')):
                setup(e)
            self.assertFalse(read(e.out/'overlap_derivation.json')['validation_used'])

    def test_pixel_overlap_and_coverage(self):
        p=windows(1700,950,800,160)
        self.assertEqual(sorted({w['x'] for w in p}),[0,640,900])
        self.assertEqual(len(p),len({w['id'] for w in p}));self.assertTrue(covered_scope(p,1700,950))
        tiny=windows(80,60,640,0);self.assertEqual(len(tiny),1)
        self.assertEqual(tiny[0]['valid_w'],80)
        with self.assertRaises(ValueError):windows(800,800,640,640)

    def test_roi_keep_original_and_intersection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'roi.json'
            save(p,[{'mode':1,'pts':[[0,0],[160,0],[160,100],[0,100]]},
                    {'mode':2,'pts':[[0,0],[120,0],[120,100],[0,100]]}])
            roi=ROI({'path':str(p),'mode':'filter_only','feather':3,'blur_kernel':3},200,100)
            frame=np.arange(200*100*3,dtype=np.uint8).reshape(100,200,3)
            np.testing.assert_array_equal(roi.apply(frame),frame)
            result=windows(200,100,100,0,roi)
            self.assertEqual(len(result),1);self.assertEqual(result[0]['x'],100)
            self.assertTrue(covered_scope(result,200,100,roi))
            self.assertFalse(covered_scope(result,200,100))

    def test_deduplicate_actual_windows_not_count(self):
        e=SimpleNamespace(width=650,height=650,roi=None,cfg={'reference':{'size':640,'overlap_ratio':.25},
                          'candidates':{'sizes':[640],'overlap_pixels':[0,80,160]},
                          'dual_scale_baseline':[{'size':640,'overlap_px':0}]})
        p,_=plans(e);self.assertEqual(len(p),1);self.assertEqual(len(p[0]['aliases']),3)
        e.width=1500;e.height=1500
        p,_=plans(e);self.assertGreater(len(p),1)

    def test_no_reference_is_na(self):
        r=frame_report([],[],Q);m=metrics([r],Q)
        self.assertIsNone(m['reference_recovery']);self.assertFalse(m['passes']);self.assertEqual(m['status'],'not_applicable')
        a=detection([50,50,40,20,0],0,.9,[])
        m=metrics([frame_report([a],[],Q)],Q);self.assertEqual(m['reference_recovery'],0);self.assertFalse(m['passes'])
        m=metrics([frame_report([a],[a],Q)],Q,True);self.assertFalse(m['sufficient_samples']);self.assertFalse(m['passes'])

    def test_temporal_holdout_guard_and_range(self):
        c={'start_seconds':2,'end_seconds':18,'blocks':6,'calibration_frames':8,'validation_frames':4,
           'validation_block_fraction':1/3,'seed':7,'guard_frames':5}
        s=samples(1000,30,c);self.assertEqual(s,samples(1000,30,c))
        self.assertTrue(all(60<=f<540 for f in s['calibration']+s['validation']))
        self.assertTrue(all(abs(a-b)>10 for a in s['calibration'] for b in s['validation']))

    def test_selection_fallback_and_pareto(self):
        def s(name,time,passes,recovery):return {'id':name,'mean_seconds':time,'metrics':{'passes':passes,'reference_recovery':recovery}}
        ref=s('reference',1,True,1);bad=s('L1280_O0',.2,False,.9)
        self.assertEqual(choose([ref,bad])[0],'reference')
        slow=s('L800_O80',2,True,1);self.assertEqual(choose([ref,slow])[1],'no_measured_speedup')
        good=s('L960_O160',.5,True,.995);self.assertEqual(choose([ref,bad,good])[0],good['id'])
        dominated=s('L1120_O160',.8,True,.994)
        self.assertNotIn(dominated['id'],pareto([ref,good,dominated]))

    def test_independent_validation_failure_falls_back(self):
        from scene_slice.experiment import validate
        from mixed_slice.core import read
        with tempfile.TemporaryDirectory() as tmp:
            ref={'id':'reference','windows':[]};selected={'id':'candidate','windows':[]}
            e=SimpleNamespace(out=Path(tmp),run_token='test',width=10,height=10,cfg={'execution_scope':'test'})
            save(e.out/'selected.json',{'run_token':'test','reference_plan':ref,'selected_plan':selected,'fallback_reference':False})
            summaries=[{'id':'reference','mean_seconds':1.,'metrics':{'passes':True}},
                       {'id':'candidate','mean_seconds':.5,'metrics':{'passes':False}}]
            with patch('scene_slice.experiment.setup',return_value=({},[],{'id':'dual_scale'})),patch('scene_slice.experiment.evaluate',return_value=summaries),patch('scene_slice.experiment.draw_layout'):
                result=validate(e)
            self.assertFalse(result['independent_validation_passed'])
            self.assertEqual(result['plan']['id'],'reference');self.assertFalse(result['optimization_success'])
            self.assertIsNone(result['seconds_saved_per_frame'])
            self.assertEqual(read(e.out/'selected.json')['selected_plan']['id'],'candidate')

if __name__=='__main__':unittest.main()
