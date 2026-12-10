"""Manual 200-epoch scratch training: MobileNetV4 + VoVGSCSP + GSConv."""
import argparse
import json
from pathlib import Path

from prune_mobilenetv4_obb import ROOT, torch, YOLO
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.nn.modules.block import C3k2
from ultralytics.utils import YAML
from slimneck_candidate_modules import VoVGSCSP, SlimGSConv

CONFIG=ROOT/'ultralytics/cfg/models/26/yolo26-mobilenetv4-obb.yaml'
FUSION=(8,11,14,17)
DOWNSAMPLE=(12,15)


def inspect_structure(model):
    assert all(isinstance(model.model[i],VoVGSCSP) for i in FUSION)
    assert all(isinstance(model.model[i],SlimGSConv) for i in DOWNSAMPLE)
    assert sum(isinstance(m,VoVGSCSP) for m in model.modules())==4
    assert sum(isinstance(m,SlimGSConv) for m in model.modules())==10
    assert isinstance(model.model[0].backbone.layer5,torch.nn.Identity)
    params=sum(p.numel() for p in model.parameters())
    assert params==1759344,params
    return dict(parameters=params,fusion_layers=list(FUSION),downsample_layers=list(DOWNSAMPLE),
                initialization='scratch',activation='SiLU',expansion=.5)


class SlimNeckOBBTrainer(OBBTrainer):
    def get_model(self,cfg=None,weights=None,verbose=True):
        if weights is not None:
            raise ValueError('This launcher matches baseline scratch initialization; pretrained checkpoints are not accepted.')
        model=super().get_model(cfg,weights,verbose)
        for i in (*FUSION,*DOWNSAMPLE):
            old=model.model[i]
            if i in FUSION:
                assert isinstance(old,C3k2)
                new=VoVGSCSP(old.cv1.conv.in_channels,old.cv2.conv.out_channels)
            else:
                assert old.conv.kernel_size==(3,3) and old.conv.stride==(2,2)
                new=SlimGSConv(old.conv.in_channels,old.conv.out_channels,3,2)
            new.i=old.i;new.f=old.f;new.type=type(new).__name__
            new.np=sum(p.numel() for p in new.parameters())
            model.model[i]=new
        model.model[0].backbone.layer5=torch.nn.Identity()
        model.model[0].np=sum(p.numel() for p in model.model[0].parameters())
        model.slimneck_design=inspect_structure(model)
        print('SlimNeck structure verified: '+json.dumps(model.slimneck_design),flush=True)
        return model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=200)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--device',default='0')
    parser.add_argument('--lr0',type=float,default=.01)
    parser.add_argument('--name',default='exp_mobilenetv4_slimneck_scratch200')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    data=YAML.load(str(ROOT/'obb.yaml'))
    for split in ('train','val'):
        assert (Path(data['path'])/data[split]).is_dir(),f'Missing {split} directory'
    if args.check_only:
        from ultralytics.cfg import get_cfg
        from try_c3k2_ghost import tensors
        trainer=SlimNeckOBBTrainer.__new__(SlimNeckOBBTrainer)
        trainer.data={'nc':len(data['names']),'channels':3,'names':data['names']}
        trainer.args=get_cfg()
        torch.manual_seed(0);torch.set_num_threads(4)
        model=trainer.get_model(cfg=str(CONFIG),verbose=False).train()
        values=list(tensors(model(torch.rand(2,3,128,128))))
        assert values and all(torch.isfinite(v).all() for v in values)
        sum(v.float().square().mean() for v in values if v.requires_grad).backward()
        for i in (*FUSION,*DOWNSAMPLE):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.model[i].parameters()),i
        print(json.dumps(dict(check='PASSED',training_started=False,**inspect_structure(model))))
        return
    baseline=YAML.load(str(ROOT/'runs/obb/exp_yolo26_mobilenetv4_200/args.yaml'))
    augment={k:baseline[k] for k in ('hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear',
        'perspective','flipud','fliplr','mosaic','mixup','cutmix','copy_paste','close_mosaic')}
    model=YOLO(str(CONFIG))
    model.train(trainer=SlimNeckOBBTrainer,data=str(ROOT/'obb.yaml'),
        epochs=args.epochs,batch=args.batch,imgsz=640,device=args.device,workers=args.workers,
        project=str(ROOT/'runs/obb'),name=args.name,exist_ok=False,
        optimizer='SGD',lr0=args.lr0,lrf=.01,momentum=.937,weight_decay=.0005,
        warmup_epochs=3,warmup_bias_lr=.1,warmup_momentum=.8,
        patience=0,seed=0,deterministic=True,amp=True,pretrained=False,resume=False,
        freeze=None,rect=False,cos_lr=False,cache=False,val=True,save=True,plots=True,**augment)


if __name__=='__main__':main()
