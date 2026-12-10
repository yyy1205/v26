"""Verify every emitted frame of the five-arm, four-segment run."""
import json,hashlib
from pathlib import Path

root=Path('outputs/four_segments_newroi_entry80_gt7');reports={};protocols=[]
expected=['A_nms','B_ios_conf','C_ios_area','E_short_recovery','F_full_recovery']
for i in range(4):
    folder=root/f'segment{i+1}_{i*30}_{(i+1)*30}'
    p=json.loads((folder/'protocol.json').read_text());protocols.append(p)
    assert list(p['variants'])==expected
    assert set(p['variants'].values())=={'A_nms','B_ios_conf','C_ios_area'}
    assert p['independent_initialization']
    assert p['gt_sha256']==hashlib.sha256(Path(p['gt']).read_bytes()).hexdigest()
    assert p['roi_sha256']==hashlib.sha256(Path(p['detector']['roi']['path']).read_bytes()).hexdigest()
    for policy in p['policies'].values():
        assert policy['entry_boundary_px']==80 and policy['boundary_px']==60 and policy['startup_frames']==10
    arms={};det_hash={}
    for name in expected:
        count=0;digest=hashlib.sha256()
        for line in (folder/f'{name}.jsonl').open():
            row=json.loads(line);assert row['frame']==p['start_frame']+count
            a=row['audit'];assert a['truncated']==a['rejected']==a['stitched_pairs']==0,(name,row['frame'])
            assert not any('_is_trunc' in d or '_trunc_score' in d for d in row['detections'])
            digest.update(json.dumps(row['detections'],sort_keys=True).encode());count+=1
        assert count==p['frames'];det_hash[name]=digest.hexdigest()
        arms[name]=dict(checked_frames=count,truncated=0,rejected=0,stitched_pairs=0)
    assert det_hash['C_ios_area']==det_hash['E_short_recovery']==det_hash['F_full_recovery']
    (folder/'no_truncation_check.json').write_text(json.dumps(arms,indent=2))
    reports[f'segment{i+1}']=dict(arms=arms,identical_C_E_F_detections=True)
for p in protocols[1:]:
    assert p['start_frame']==protocols[protocols.index(p)-1]['stop_frame_exclusive']
    for key in ['gt_sha256','roi_sha256','detector','tracker','policies','windows','reid_sha256','source_hashes']:
        assert p[key]==protocols[0][key]
result=dict(verified=True,frames=sum(p['frames'] for p in protocols),arm_frame_records=sum(p['frames'] for p in protocols)*5,
            identical_protocol_across_segments=True,segments=reports)
(root/'verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='segments'}))
