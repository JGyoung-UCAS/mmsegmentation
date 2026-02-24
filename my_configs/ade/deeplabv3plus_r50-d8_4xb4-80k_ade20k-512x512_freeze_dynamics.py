_base_ = [
    '../../configs/_base_/models/deeplabv3plus_r50-d8.py', '../../configs/_base_/datasets/ade20k.py',
    '../../configs/_base_/default_runtime.py', '../../configs/_base_/schedules/schedule_80k.py'
]
crop_size = (512, 512)



# model=dict(pretrained=None,backbone=dict(frozen_stages=0,init_cfg=dict(type='Pretrained',
# checkpoint='/data/young/codes/Robust_Vision/local_results/robust_exp/vr/train_from_scratch/in1k/resnet50_imagenet_baseline_mm/resnet50_vlc_baseline.pth')))

data_preprocessor = dict(size=crop_size,size_divisor=None)

model = dict(pretrained='/data2/yangjiangang/codes/Robust_Vision_previous/local_results/robust_exp/vr/finetune/rewind/in1k/freeze_stem_dynamics/resnet50_vlc/resnet50_imagenet_baseline_mm_te0_s829/resnet50_vlc_stem_dynamic.pth',
    backbone=dict(frozen_stages=0),
    data_preprocessor=data_preprocessor,
    decode_head=dict(num_classes=150),
    auxiliary_head=dict(num_classes=150))

#size_divisor=None
# model=dict(backbone=dict(frozen_stages=0,init_cfg=dict(type='Pretrained',
# checkpoint='/data/young/codes/Robust_Vision/local_results/robust_exp/vr/train_from_scratch/in1k/resnet50_imagenet_baseline_mm/model_best.pth.tar')))


#model=dict()
#model = dict(pretrained='torchvision://resnet50', backbone=dict(type='ResNet'))