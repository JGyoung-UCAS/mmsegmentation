_base_ = [
    '../../configs/_base_/models/deeplabv3plus_r50-d8.py',
    '../../configs/_base_/datasets/cityscapes.py', '../../configs/_base_/default_runtime.py',
    '../../configs/_base_/schedules/schedule_40k.py'
]
crop_size = (512, 1024)
data_preprocessor = dict(size=crop_size)

model = dict(pretrained='/data2/yangjiangang/codes/Robust_Vision_previous/local_results/robust_exp/vr/finetune/rewind/in1k/freeze_stem_dynamics/resnet50_vlc/resnet50_imagenet_baseline_mm_te0_s829/resnet50_vlc_stem_dynamic.pth',
    backbone=dict(frozen_stages=0),
    data_preprocessor=data_preprocessor)
