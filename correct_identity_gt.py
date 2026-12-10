"""Apply user-confirmed GT135 -> GT134 correction and rescore frozen predictions."""
import hashlib
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import motmetrics as mm
from run_fragment_ablation_30s import GT, ROOT, load_gt, ious
from mixed_slice.roi import ROI


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--merge-transfer', action='store_true', help='Also apply user-confirmed GT155 -> GT480 identity correction')
    parser.add_argument('--repair-geometry', action='store_true', help='Repair GT480 frames797-813 from inspected GT keyframes796/814')
    args = parser.parse_args()
    if args.repair_geometry:args.merge_transfer=True
    source = ROOT / 'outputs/identity_recovery_slim1600r20_8d'
    out = source / ('corrected_gt_v3' if args.repair_geometry else 'corrected_gt_v2' if args.merge_transfer else 'corrected_gt134_135')
    out.mkdir(exist_ok=True)
    tree = ET.parse(GT)
    root = tree.getroot()
    mapping = {135:134, **({155:480} if args.merge_transfer else {})}
    before = sorted((mapping.get(int(t.get('id')), int(t.get('id'))), ET.tostring(x))
                    for t in root.findall('track') for x in t)
    for old, new in mapping.items():
        a, b = [root.find(f"track[@id='{i}']") for i in (new, old)]
        assert a is not None and b is not None
        assert a.get('label') == b.get('label')
        frames_a = {int(x.get('frame')) for x in a if x.tag in ('box', 'polygon')}
        frames_b = {int(x.get('frame')) for x in b if x.tag in ('box', 'polygon')}
        assert not frames_a & frames_b, f'Overlapping annotation frames: {old}, {new}'
        for x in list(b):
            a.append(x)
        a[:] = sorted(a, key=lambda x:int(x.get('frame', -1)))
        root.remove(b)
    after = sorted((int(t.get('id')), ET.tostring(x)) for t in root.findall('track') for x in t)
    assert before == after, 'Unexpected geometry/attribute change'
    repairs=[]
    if args.repair_geometry:
        track=root.find("track[@id='480']")
        nodes={int(x.get('frame')):x for x in track}
        left,right=nodes[796],nodes[814]
        keys=['xtl','ytl','xbr','ybr','rotation']
        for f in range(797,814):
            node=nodes.get(f)
            original_attrs=None if node is None else dict(node.attrib)
            if node is None:
                node=ET.SubElement(track,'box',dict(left.attrib))
            node.set('frame',str(f));node.set('keyframe','0');node.set('outside','0')
            alpha=(f-796)/18
            for key in keys:node.set(key,f'{(1-alpha)*float(left.get(key))+alpha*float(right.get(key)):.2f}')
            repairs.append(dict(frame=f,before=original_attrs,after=dict(node.attrib)))
        track[:]=sorted(track,key=lambda x:int(x.get('frame')))
    corrected = out / ('mota_corrected_v3.xml' if args.repair_geometry else 'mota_corrected_v2.xml' if args.merge_transfer else 'mota_gt135_to134.xml')
    tree.write(corrected, encoding='utf-8', xml_declaration=True)
    manifest = dict(original_gt=str(GT), corrected_gt=str(corrected), mapping=mapping,
                    reason='User confirmed identity annotation errors after reviewing the visualizations.',
                    scope='Merge full tracks according to mapping. Preserve all annotated nodes, outside flags and missing frames. No interpolation or copying predicted boxes.',
                    original_sha256=hashlib.sha256(GT.read_bytes()).hexdigest(),
                    corrected_sha256=hashlib.sha256(corrected.read_bytes()).hexdigest())
    if repairs:
        manifest['geometry_repair']=dict(track=480,frames=[797,813],anchors=[796,814],
            method='Linear interpolation between existing GT boxes, visually checked against raw video. No detector predictions used.',
            changes=repairs)
        manifest['scope']='Identity merges plus GT480 geometry repair frames797-813; 5 visible observations restored at809-813.'
    save(out / 'gt_correction.json', manifest)
    summary = json.loads((source / 'summary.json').read_text())
    p = json.loads((ROOT / 'outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned/protocol.json').read_text())
    roi = ROI(dict(path=p['roi'], mode='filter_only', feather=51, blur_kernel=101), p['width'], p['height'])
    gt = load_gt(summary['frames'], roi, corrected)
    original = load_gt(summary['frames'], roi)
    assert sum(map(len, gt.values())) == sum(map(len, original.values())) + (5 if args.repair_geometry else 0)
    mh = mm.metrics.create()
    for name in ('baseline', 'recovery'):
        acc = mm.MOTAccumulator(auto_id=True)
        count = 0
        prediction = source / f'{name}.jsonl'
        for line in prediction.open():
            r = json.loads(line)
            assert r['frame'] == count
            g, tracks = gt[count], r['tracks']
            assert len({x['id'] for x in g}) == len(g)
            sim = ious([x['xywhr'] for x in g], [x[:5] for x in tracks])
            dist = 1 - sim
            dist[sim < .5] = np.nan
            acc.update([x['id'] for x in g], [int(x[5]) for x in tracks], dist)
            count += 1
        assert count == summary['frames']
        metrics = mh.compute(acc, metrics=['mota','idf1','precision','recall','num_switches',
                            'num_fragmentations','num_false_positives','num_misses'], name=name).iloc[0].to_dict()
        metrics['ms_per_frame'] = summary['results'][name]['ms_per_frame']
        metrics['switches'] = [dict(frame=int(idx[0]), gt=int(row.OId), id=int(row.HId))
                               for idx, row in acc.events[acc.events.Type == 'SWITCH'].iterrows()]
        metrics['num_transfers'] = int((acc.events.Type == 'TRANSFER').sum())
        summary['results'][name] = metrics
        acc.events.to_csv(out / f'{name}_mot_events.csv')
        manifest[f'{name}_predictions_sha256'] = hashlib.sha256(prediction.read_bytes()).hexdigest()
        print(name, json.dumps(metrics), flush=True)
    summary['gt_correction'] = manifest
    summary['timing_note'] = 'Original tracking timings retained; only GT evaluation rerun.'
    save(out / 'summary.json', summary)
    save(out / 'gt_correction.json', manifest)
    (out / 'recovery_events.json').write_bytes((source / 'recovery_events.json').read_bytes())


if __name__ == '__main__':
    main()
