from experiment_slicing_visualization import *

torch.set_num_threads(4)
q=read(OUT/'protocol.json'); e=Engine(q['config'],OUT/'engine');e.warmup()
records=[]
for f in q['frames']:
    frame=e.frame(f);r=e.predict([frame])[0]
    boxes=[] if r.obb is None else r.obb.xywhr.cpu().numpy().tolist()
    conf=[] if r.obb is None else r.obb.conf.cpu().numpy().tolist()
    records.append({'frame':f,'raw_count_at_conf03':len(boxes),'confidences':conf,'boxes':boxes})
save(OUT/'whole_raw_audit.json',records)
print('RAW TOTAL AT CONF 0.3',sum(r['raw_count_at_conf03'] for r in records),flush=True)
e.cap.release()
