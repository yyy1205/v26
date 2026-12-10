Set-Location -LiteralPath $PSScriptRoot
& 'D:\anaconda\envs\YOLOv8-Deepsort\python.exe' -u '.\train_yolo26s_slimneck_200.py' --epochs 200 --batch 16 --name exp_yolo26s_slimneck_scratch200_manual
exit $LASTEXITCODE
