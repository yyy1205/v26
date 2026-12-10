# -*- coding: utf-8 -*-
from experiment_whole_resolutions_png import *
from mixed_slice.roi import ROI

q=read(OUT/'protocol.json');roi=ROI(q['config']['roi'],5120,2700)
frames=q['representative_frames'];gt=load_gt(set(frames),roi);cap=cv2.VideoCapture(q['config']['video'])
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,frame=cap.read();assert ok
    for name in ARMS:
        entry=read(OUT/'frames'/f'{f:06d}_{name}.json');pred=entry['predictions'];pairs=human_pairs(pred,gt[f],matrix(pred,gt[f]))
        assert len(pairs)==sum(t[0] for t in entry['tp'])
        im=render(frame,pred,gt[f],pairs,f,name,roi)
        path=OUT/'png'/f'frame_{f:06d}'/(name+'.png')
        assert cv2.imwrite(str(path),im,[cv2.IMWRITE_PNG_COMPRESSION,4])
    print('Redrawn',f,flush=True)
cap.release()
save(OUT/'render_settings.json',{'font':'cv2.FONT_HERSHEY_SIMPLEX','legend_font_scale':4.0,'legend_thickness':6,'error_font_scale':4.5,'error_thickness':7,'error_outline_thickness':12,'error_labels':'one per type, densest neighborhood within300 original pixels; all boxes retained','legend_width':'automatic text width','legend_origin':[15,15],'legend_bottom':515,'legend_text_origin':[39,120],'legend_line_spacing':120,'frame_number_on_image':False,'roi_line_thickness':8,'roi_colors_BGR':{'1_keep_inside':[0,220,255],'2_keep_outside':[255,140,0]},'box_line_thickness':3,'FN_dash_px':7,'FN_period_px':12,'arrow_thickness':4,'arrow_tip_length':.12,'error_anchor_offset':[110,-120],'roi':'display-only snap of rightmost vertices within32px and bottommost within24px to image border; evaluation mask unchanged','original_size':[5120,2700],'prediction_changes':False})
save(OUT/'roi_parameters.json',{'image_size':[5120,2700],'mode_meaning':{'1':'include interior','2':'exclude interior / keep outside subject to inclusion polygons'},'effective_region':'union(mode1 interiors) minus union(mode2 interiors)','inference_roi_config':q['config']['roi'],'original_roi_file':read(q['config']['roi']['path']),'evaluation_polygons':roi.polygons,'display_polygons':display_roi_polygons(roi),'evaluation_changed':False})
(OUT/'drawing_parameters.md').write_text('ROI黄色IN：保留多边形内部；蓝色OUT：排除多边形内部，保留其外部与IN区域的交集。两类多边形独立绘制，不再将最终掩膜所有边界画为同一颜色。\n\nROI线宽8像素；黑框字体4.0、线宽6；FP/FN字体4.5、线宽7、暗色描边12。每类错误仅标注一个300像素邻域最密集位置。图上不显示帧号，帧号保留在文件路径和清单中。\n\n绘图参数见render_settings.json，原始/评价/显示ROI坐标见roi_parameters.json。显示ROI右侧和底部端点延伸至图像边缘，评价ROI与检测统计未改变。\n',encoding='utf-8')
