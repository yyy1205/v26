"""Real inference stage profiling, separate from the original benchmark."""
import os
from pathlib import Path
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).parent/'.tmp-ultralytics-config'))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import time
import numpy as np
from mixed_slice.core import read,save,grid
from mixed_slice.engine import Engine,sync

c=read('mixed_slices_0037_roi.json');source=Path(c['output']);c['output']+='_stage_profile'
e=Engine(c,c['output']);e.warmup()
frames=read(source/'samples.json')['validation'][::4]
stages={};rows=[]
def measure(name,fn):
    def wrapped(*args,**kwargs):
        sync();start=time.perf_counter();result=fn(*args,**kwargs);sync()
        stages[name]=stages.get(name,0.)+time.perf_counter()-start
        return result
    return wrapped
e.roi.apply=measure('roi',e.roi.apply)
e.predict=measure('model_call',e.predict)
e.fuse=measure('fusion',e.fuse)
schemes={'fixed_640':grid(e.width,e.height,640,.25),
         'joint_960_1280':grid(e.width,e.height,960,.25)+grid(e.width,e.height,1280,.25)}
for k,index in enumerate(frames):
    frame=e.frame(index)
    names=list(schemes) if k%2==0 else list(reversed(schemes))
    for name in names:
        for repeat in range(2):
            stages.clear();pred,total=e.timed(index,frame,schemes[name])
            rows.append({'scheme':name,'frame':index,'repeat':repeat,'total':total,**stages,
                         'other':total-sum(stages.values()),'detections':len(pred)})
    print('profile frame',index,flush=True)
summary={name:{key:float(np.mean([r[key] for r in rows if r['scheme']==name])) for key in ['total','roi','model_call','fusion','other']} for name in schemes}
save(Path(c['output'])/'stages.json',{'protocol':'5 held-out frames, 2 repeats; true inference, CUDA synchronized; model_call includes Ultralytics preprocess/inference/postprocess. Additional instrumentation differs from original benchmark.',
                                  'summary_seconds':summary,'rows':rows})
print(summary);e.cap.release()
