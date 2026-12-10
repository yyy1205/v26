import unittest
import tempfile
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).parent/'.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import numpy as np
import torch
from types import SimpleNamespace
from unittest.mock import patch
from mixed_slice.core import *
from mixed_slice.engine import Engine
from mixed_slice import fusion

Q={'match_iou':.5,'quality_iou':.7,'center_error_px':5,'retention':.99,'qualified_retention':.99,'per_frame_qualified_retention':.95}


class MixedSliceTests(unittest.TestCase):
    def test_grids(self):
        for w,h in [(3840,2160),(5120,2700),(100,80),(640,640),(641,639)]:
            for size in [640,960,1280]:
                windows=grid(w,h,size)
                self.assertEqual(len(windows),len({v['id'] for v in windows}))
                self.assertTrue(covered(windows,w,h))
                self.assertEqual(max(v['x'] for v in windows),max(0,w-size))
                self.assertEqual(max(v['y'] for v in windows),max(0,h-size))
        self.assertFalse(covered(grid(1280,640,640)[:-1],1280,640))

    def test_padding_mapping(self):
        w=window(0,0,640,100,80);im=np.zeros((80,100,3),np.uint8)
        image=crop(im,w);self.assertEqual(image.shape,(640,640,3));self.assertTrue((image[80:]==114).all())
        self.assertIsNone(map_detection([150,40,20,10,0],0,.9,w))
        w=window(320,400,960,2000,2000)
        d=map_detection([100,120,80,30,.2],1,.8,w)
        np.testing.assert_allclose(d['xywhr'],[420,520,80,30,.2])
        np.testing.assert_allclose(np.mean(d['points'],axis=0),[420,520],atol=1e-4)

    def test_cardinality_first(self):
        a=np.array([[1.,.51],[.51,.49]])
        self.assertEqual(set(assignment(a,a>=.5)),{(0,1),(1,0)})
        b=np.ones((2,1));self.assertEqual(len(assignment(b,b>.5)),1)

    def test_comparison(self):
        a=detection([50,50,40,20,0],0,.9,['a'])
        wrong=detection([50,50,40,20,0],1,.9,['b'])
        r=compare([a],[wrong],Q);self.assertEqual(r['matched'],0);self.assertEqual(len(r['additional_detections']),1)
        r=compare([a],[a],Q);self.assertEqual(r['qualified'],1);self.assertTrue(aggregate([r],Q)['passes'])
        self.assertTrue(aggregate([compare([],[],Q)],Q)['passes'])

    def test_recall_priority_and_class_diagnostic(self):
        a=detection([50,50,80,30,0],0,.9,['a'])
        b=detection([57,50,80,30,0],0,.9,['b'])
        self.assertEqual(compare([a],[b],Q)['qualified'],0)
        recall={**Q,'center_error_px':None,'quality_iou':.5}
        self.assertEqual(compare([a],[b],recall)['qualified'],1)
        b['cls']=1;r=compare([a],[b],recall)
        self.assertEqual(r['matched'],0);self.assertEqual(r['class_agnostic_matched'],1)
        self.assertEqual(len(r['class_change_matches']),1)

    def test_roi_exclusion_and_filter(self):
        from mixed_slice.roi import ROI
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'roi.json'
            save(p,{'roi_polys_modes':[{'pts':[[0,0],[100,0],[100,80],[0,80]],'mode':1},
                                     {'pts':[[40,30],[60,30],[60,50],[40,50]],'mode':2}]})
            roi=ROI({'path':str(p),'mode':'black','feather':3,'blur_kernel':3},100,80)
            self.assertTrue(roi.contains(detection([10,10,5,5,0],0,.9,[])))
            self.assertFalse(roi.contains(detection([50,40,5,5,0],0,.9,[])))
            image=roi.apply(np.full((80,100,3),255,np.uint8))
            self.assertEqual(int(image[40,50,0]),0);self.assertEqual(int(image[10,10,0]),255)

    def test_sampling_isolation(self):
        cfg={'blocks':12,'validation_block_fraction':1/3,'calibration_frames':40,'validation_frames':20,'seed':42}
        a=sample_frames(3823,cfg);self.assertEqual(a,sample_frames(3823,cfg))
        self.assertEqual(len(a['calibration']),40);self.assertEqual(len(a['validation']),20)
        self.assertFalse(set(a['calibration'])&set(a['validation']))
        for b in a['blocks']:
            other='validation' if b['split']=='calibration' else 'calibration'
            self.assertFalse(any(b['start']<=f<b['end_exclusive'] for f in a[other]))

    def test_cache_identity(self):
        base={'model':'a','video':'b','frame':1,'window':window(0,0,640,1000,1000),'conf':.3,'version':'v1'}
        for key,value in [('model','c'),('video','c'),('frame',2),('window',window(100,0,640,1000,1000)),('conf',.4),('version','v2')]:
            self.assertNotEqual(digest(base),digest({**base,key:value}))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data.json';save(path,base);self.assertEqual(read(path),base)

    def test_refusion_add_delete(self):
        e=Engine.__new__(Engine)
        e.cfg={'fusion':{'minimum_side_px':0,'nms_iou':.2},'inference':{'max_frame_detections':0}}
        fusion.frame_width=2000;fusion.frame_height=2000
        a=detection([400,400,80,30,0],0,.9,['a'],[0,0,960,960])
        b=detection([400,400,85,30,0],0,.8,['b'],[0,0,1280,1280])
        c=detection([600,400,80,30,0],0,.8,['c'],[0,0,960,960])
        before=digest([a,b,c]);merged=e.fuse([a,b,c]);self.assertEqual(len(merged),2)
        self.assertEqual(digest([a,b,c]),before)
        self.assertEqual(e.fuse([a,c])[0]['xywhr'][2],80)
        self.assertEqual(e.fuse([b,c])[0]['xywhr'][2],85)
        self.assertEqual(set(merged[0]['sources']),{'a','b'})

    def test_tracking_fragment_filter_and_fusion_parity(self):
        import ast,copy
        source=ast.parse(Path('tracktworoi.py').read_text(encoding='utf-8-sig'))
        names={n for n in vars(fusion) if n.startswith('_') and callable(getattr(fusion,n))}
        definitions=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in names]
        namespace=dict(vars(fusion));namespace.update(frame_width=2000,frame_height=2000)
        exec(compile(ast.Module(body=definitions,type_ignores=[]),'tracking_fusion_snapshot','exec'),namespace)
        e=Engine.__new__(Engine);e.cfg={'fusion':{'minimum_side_px':20,'nms_iou':.2},'inference':{'max_frame_detections':0}}
        fusion.frame_width=2000;fusion.frame_height=2000
        raw=[detection([400,400,80,40,0],0,.9,['a'],[0,0,960,960]),
             detection([400,400,85,40,0],0,.8,['b'],[0,0,1280,1280]),
             detection([700,700,79,5,0],0,.99,['c'],[0,0,960,960]),
             detection([800,700,40,19.99,0],0,.99,['d'],[0,0,960,960]),
             detection([900,700,60,20,0],0,.9,['e'],[0,0,1280,1280])]
        cleaned=[copy.deepcopy(d) for d in raw if min(d['xywhr'][2:4])>=20]
        for d in cleaned:d['xywhr']=np.array(d['xywhr'],np.float32)
        expected=namespace['_full_detection_pipeline'](cleaned,nms_iou_thr=.2)
        actual=e.fuse(raw)
        self.assertEqual(len(actual),2);self.assertEqual(len(actual),len(expected))
        for a,b in zip(actual,expected):
            np.testing.assert_allclose(a['xywhr'],b['xywhr'])
            self.assertEqual(a['cls'],b['cls']);self.assertAlmostEqual(a['conf'],b['conf'])

    def test_candidates_can_cross_grid_seams(self):
        cfg={'snap_px':40,'context_px':10,'max_candidates':20}
        options=candidates([{'xywhr':[1000,1000,80,30,0]}],960,3000,2000,cfg,[])
        self.assertTrue(options)
        self.assertTrue(any(w['x']<960<w['x']+960 for w in options))

    def test_raw_cache_reuse_and_pixel_invalidation(self):
        class Boxes:
            xywhr=torch.tensor([[20.,20.,10.,5.,.2]])
            cls=torch.tensor([0.]);conf=torch.tensor([.9])
            def __len__(self):return 1
        with tempfile.TemporaryDirectory() as tmp, patch('mixed_slice.engine.sync'):
            e=Engine.__new__(Engine);e.out=Path(tmp);e.token='model-video-config-v1'
            e.cfg={'inference':{'batch_size':2,'max_det':100}}
            e.memory={};e.batch_costs=[];calls=[]
            def predict(images):
                calls.append(len(images));return [SimpleNamespace(obb=Boxes()) for _ in images]
            e.predict=predict;frame=np.zeros((80,100,3),np.uint8)
            windows=[window(0,0,640,100,80)]
            first=e.raw(0,frame,windows);self.assertEqual(len(calls),1)
            e.memory.clear()  # Exercise disk restoration, not just in-memory lookup.
            self.assertEqual(e.raw(0,frame,windows),first);self.assertEqual(len(calls),1)
            frame[0,0]=1;e.raw(0,frame,windows);self.assertEqual(len(calls),2)
            e.raw(1,frame,windows);self.assertEqual(len(calls),3)
            e.token='different-model';e.raw(1,frame,windows);self.assertEqual(len(calls),4)
            e.raw(1,frame,windows,cached=False);self.assertEqual(len(calls),5)


if __name__=='__main__':unittest.main()
