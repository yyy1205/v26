import json,cv2,xml.etree.ElementTree as ET
from pathlib import Path
root=Path('outputs/identity_recovery_slim1600r20_8d/corrected_gt_v2')
t=ET.parse(root/'mota_corrected_v2.xml').getroot().find("track[@id='480']")
for b in t:
    f=int(b.get('frame'))
    if 750<=f<=814 and (b.get('keyframe')=='1' or f%5==0):print(dict(b.attrib))
p=json.loads(Path('outputs/fragment_ablation_0037_30s_1600r20_8d_slimpruned/protocol.json').read_text())
cap=cv2.VideoCapture(p['video']);out=root/'geometry_review';out.mkdir(exist_ok=True)
for f in [780,790,800,808,811,814]:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
    # Fixed native crop; reference ticks every 20 native pixels, no predictions.
    x,y=4450,1790;crop=cv2.resize(img[y:1990,x:4900],(1350,600))
    for px in range(0,450,20):
        cv2.line(crop,(px*3,0),(px*3,12),(0,255,255),1)
        cv2.putText(crop,str(x+px),(px*3,30),0,.35,(0,255,255),1)
    for py in range(0,200,20):
        cv2.line(crop,(0,py*3),(12,py*3),(0,255,255),1)
        cv2.putText(crop,str(y+py),(0,py*3+12),0,.35,(0,255,255),1)
    cv2.imwrite(str(out/f'raw_{f}.jpg'),crop)
cap.release()
