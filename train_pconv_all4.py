"""Manually launch topology-preserving training of the all-four PConv candidate."""
import argparse
from pathlib import Path
import json

from prune_mobilenetv4_obb import ROOT, torch, YOLO
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.nn.modules.block import Bottleneck
from pconv_candidate_modules import FasterInnerBlock, PartialSpatialConv
from ultralytics.utils import YAML

CONFIG = ROOT / 'ultralytics/cfg/models/26/yolo26-mobilenetv4-obb.yaml'


def inspect_structure(model):
    layers = {}
    for i in (8, 11, 14, 17):
        blocks = [m for m in model.model[i].modules() if isinstance(m, FasterInnerBlock)]
        assert len(blocks) == 2, f'Layer {i}: expected 2 FasterInnerBlocks, got {len(blocks)}'
        assert all(b.spatial.active * 4 == b.spatial.active + b.spatial.passive for b in blocks)
        layers[str(i)] = len(blocks)
    assert sum(isinstance(m, PartialSpatialConv) for m in model.modules()) == 8
    assert isinstance(model.model[0].backbone.layer5, torch.nn.Identity)
    return dict(layers=layers, parameters=sum(p.numel() for p in model.parameters()))


class PConvOBBTrainer(OBBTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None:
            raise ValueError('This experiment matches the baseline scratch initialization; no trained checkpoint allowed.')
        model = super().get_model(cfg, weights, verbose)
        for i in (8, 11, 14, 17):
            outer = model.model[i]
            for inner in outer.m:
                for j, old in enumerate(inner.m):
                    assert isinstance(old, Bottleneck)
                    c = old.cv1.conv.in_channels
                    assert c == old.cv2.conv.out_channels
                    inner.m[j] = FasterInnerBlock(c)
            outer.np = sum(p.numel() for p in outer.parameters())
        model.model[0].backbone.layer5 = torch.nn.Identity()
        model.model[0].np = sum(p.numel() for p in model.model[0].parameters())
        print('PConv structure verified:', inspect_structure(model), flush=True)
        return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='0')
    parser.add_argument('--lr0', type=float, default=.01)
    parser.add_argument('--name', default='exp_mobilenetv4_pconv_all4_scratch200')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    data = YAML.load(str(ROOT / 'obb.yaml'))
    for split in ('train', 'val'):
        assert (Path(data['path']) / data[split]).is_dir(), f'Missing {split} data'
    if args.check_only:
        # Exercise the same model construction used by training, without starting a trainer.
        trainer = PConvOBBTrainer.__new__(PConvOBBTrainer)
        trainer.data = {'nc': len(data['names']), 'channels': 3, 'names': data['names']}
        from ultralytics.cfg import get_cfg
        trainer.args = get_cfg()
        torch.manual_seed(0)
        torch.set_num_threads(4)
        model = trainer.get_model(cfg=str(CONFIG), verbose=False).train()
        summary = inspect_structure(model)
        from try_c3k2_ghost import tensors
        output = list(tensors(model(torch.rand(2, 3, 128, 128))))
        assert output and all(torch.isfinite(t).all() for t in output)
        loss = sum(t.float().square().mean() for t in output if t.requires_grad)
        loss.backward()
        for name, m in model.named_modules():
            if isinstance(m, FasterInnerBlock):
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()), name
        print(json.dumps(dict(check='PASSED', training_started=False, **summary)))
        return
    source_args = YAML.load(str(ROOT / 'runs/obb/exp_yolo26_mobilenetv4_200/args.yaml'))
    yolo = YOLO(str(CONFIG))
    # Match baseline scratch training and augmentations.
    augment = {k: source_args[k] for k in (
        'hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear','perspective',
        'flipud','fliplr','mosaic','mixup','cutmix','copy_paste','close_mosaic')}
    yolo.train(trainer=PConvOBBTrainer, data=str(ROOT / 'obb.yaml'),
        epochs=args.epochs, batch=args.batch, imgsz=640, device=args.device, workers=args.workers,
        project=str(ROOT / 'runs/obb'), name=args.name, exist_ok=False,
        optimizer='SGD', lr0=args.lr0, lrf=.01, momentum=.937, weight_decay=.0005,
        warmup_epochs=3, warmup_bias_lr=.1, warmup_momentum=.8,
        patience=0, seed=0, deterministic=True, amp=True, pretrained=False,
        resume=False, freeze=None, rect=False, cos_lr=False, cache=False,
        val=True, save=True, plots=True, **augment)


if __name__ == '__main__':
    main()
