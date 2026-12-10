"""Ablation: original YOLO26s backbone/head widths, SlimNeck neck, 200 epochs from scratch."""
import argparse
import json
from pathlib import Path

from prune_mobilenetv4_obb import ROOT,torch,YOLO
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.extra.MoblieNetV4 import MobileNetV4Backbone
from ultralytics.utils import YAML
from slimneck_candidate_modules import VoVGSCSP,SlimGSConv

CONFIG=ROOT/'ultralytics/cfg/models/26/yolo26s-obb.yaml'
FUSION=(13,16,19,22)
DOWNSAMPLE=(17,20)


def inspect_structure(model):
    assert len(model.model)==24
    assert not any(isinstance(m,MobileNetV4Backbone) for m in model.modules())
    assert all(isinstance(model.model[i],C3k2) for i in (2,4,6,8))
    assert all(isinstance(model.model[i],VoVGSCSP) for i in FUSION)
    assert all(isinstance(model.model[i],SlimGSConv) for i in DOWNSAMPLE)
    assert sum(isinstance(m,VoVGSCSP) for m in model.modules())==4
    assert sum(isinstance(m,SlimGSConv) for m in model.modules())==10
    assert model.model[-1].f==[16,19,22]
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                backbone='original YOLO26s',scale=model.yaml.get('scale'),
                fusion_layers=list(FUSION),downsample_layers=list(DOWNSAMPLE),
                initialization='scratch',activation='SiLU',expansion=.5)


class YOLO26sSlimNeckTrainer(OBBTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        if weights is not None:
            raise ValueError('Scratch ablation: pretrained checkpoint loading is disabled.')
        model=super().get_model(cfg,weights,verbose)
        assert model.yaml.get('scale')=='s',model.yaml.get('scale')
        before=sum(p.numel() for p in model.parameters())
        assert before==10522544,before
        for i in (*FUSION,*DOWNSAMPLE):
            old=model.model[i]
            if i in FUSION:
                assert isinstance(old,C3k2)
                new=VoVGSCSP(old.cv1.conv.in_channels,old.cv2.conv.out_channels)
            else:
                assert old.conv.kernel_size==(3,3) and old.conv.stride==(2,2)
                new=SlimGSConv(old.conv.in_channels,old.conv.out_channels,3,2)
            new.i=old.i
            new.f=old.f
            new.type=type(new).__name__
            new.np=sum(p.numel() for p in new.parameters())
            model.model[i]=new
        model.slimneck_design=inspect_structure(model)
        print('YOLO26s SlimNeck structure: '+json.dumps(model.slimneck_design),flush=True)
        return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--device',default='0')
    p.add_argument('--name',default='exp_yolo26s_slimneck_scratch200_manual')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    data=YAML.load(str(ROOT/'obb.yaml'))
    for split in ('train','val'):
        assert (Path(data['path'])/data[split]).is_dir()
    # Resolve the s scale using the same alias as the original YOLO26s baseline.
    wrapper=YOLO(str(CONFIG))
    if args.check_only:
        from ultralytics.cfg import get_cfg
        from try_c3k2_ghost import tensors
        trainer=YOLO26sSlimNeckTrainer.__new__(YOLO26sSlimNeckTrainer)
        trainer.data={'nc':len(data['names']),'channels':3,'names':data['names']}
        trainer.args=get_cfg()
        torch.manual_seed(0)
        model=trainer.get_model(cfg=wrapper.model.yaml,verbose=False).train()
        values=list(tensors(model(torch.rand(2,3,128,128))))
        assert values and all(torch.isfinite(v).all() for v in values)
        sum(v.float().square().mean() for v in values if v.requires_grad).backward()
        for i in (*FUSION,*DOWNSAMPLE):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.model[i].parameters()),i
        model.eval()
        with torch.no_grad():
            assert all(torch.isfinite(v).all() for v in tensors(model(torch.zeros(1,3,640,640))))
        print(json.dumps(dict(check='PASSED',training_started=False,**inspect_structure(model))),flush=True)
        return
    destination=ROOT/'runs/obb'/args.name
    if destination.exists():
        raise FileExistsError(f'Refusing to reuse training directory: {destination}')
    baseline=YAML.load(str(ROOT/'runs/obb/exp_mobilenetv4_slimneck_scratch200/args.yaml'))
    augment={k:baseline[k] for k in ('hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear',
        'perspective','flipud','fliplr','mosaic','mixup','cutmix','copy_paste','close_mosaic')}
    wrapper.train(trainer=YOLO26sSlimNeckTrainer,data=str(ROOT/'obb.yaml'),
        epochs=args.epochs,batch=args.batch,imgsz=640,device=args.device,workers=args.workers,
        project=str(ROOT/'runs/obb'),name=args.name,exist_ok=False,
        optimizer='SGD',lr0=.01,lrf=.01,momentum=.937,weight_decay=.0005,
        warmup_epochs=3,warmup_bias_lr=.1,warmup_momentum=.8,
        patience=0,seed=0,deterministic=True,amp=True,pretrained=False,resume=False,
        freeze=None,rect=False,cos_lr=False,cache=False,val=True,save=True,plots=True,**augment)


if __name__=='__main__':main()
