from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import RegionProposalNetwork
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool
from torchvision.models.feature_extraction import create_feature_extractor


NUM_CLASSES = 5  # background + 4 classes
IMG_SIZE = 512

ANCHOR_BASE_SIZES = [8, 16, 32, 64, 128]
ASPECT_RATIOS = (0.5, 1.0, 2.0, 3.0)

# Demo mode: make detector permissive.
# Arduino threshold/NMS will filter results after model inference.
BOX_SCORE_THRESH = 0.01
BOX_NMS_THRESH = 0.90
BOX_DETECTIONS_PER_IMG = 300


class CustomBackboneWithFPN(nn.Module):
    def __init__(self, body: nn.Module, return_nodes: dict, in_channels_list: list, out_channels: int = 256):
        super().__init__()
        self.body = create_feature_extractor(body, return_nodes=return_nodes)
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=in_channels_list,
            out_channels=out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = out_channels

    def forward(self, x):
        x = self.body(x)
        x = OrderedDict((str(k), v) for k, v in x.items())
        return self.fpn(x)


def build_resnet50_fpn_backbone():
    try:
        return resnet_fpn_backbone(
            backbone_name="resnet50",
            weights=None,
            trainable_layers=5,
            returned_layers=[1, 2, 3, 4],
            extra_blocks=LastLevelMaxPool(),
        )
    except TypeError:
        return resnet_fpn_backbone(
            backbone_name="resnet50",
            pretrained=False,
            trainable_layers=5,
            returned_layers=[1, 2, 3, 4],
            extra_blocks=LastLevelMaxPool(),
        )


def build_efficientnet_b0_fpn_backbone():
    body = torchvision.models.efficientnet_b0(weights=None)
    return_nodes = {
        "features.2": "0",  # stride 4, C=24
        "features.3": "1",  # stride 8, C=40
        "features.5": "2",  # stride 16, C=112
        "features.8": "3",  # stride 32, C=1280
    }
    return CustomBackboneWithFPN(body, return_nodes, [24, 40, 112, 1280], out_channels=256)


def build_convnext_tiny_fpn_backbone():
    body = torchvision.models.convnext_tiny(weights=None)
    return_nodes = {
        "features.1": "0",  # stride 4, C=96
        "features.3": "1",  # stride 8, C=192
        "features.5": "2",  # stride 16, C=384
        "features.7": "3",  # stride 32, C=768
    }
    return CustomBackboneWithFPN(body, return_nodes, [96, 192, 384, 768], out_channels=256)


def build_mobilenet_v3_large_fpn_backbone():
    body = torchvision.models.mobilenet_v3_large(weights=None)
    return_nodes = {
        "features.3": "0",   # stride 4, C=24
        "features.6": "1",   # stride 8, C=40
        "features.12": "2",  # stride 16, C=112
        "features.16": "3",  # stride 32, C=960
    }
    return CustomBackboneWithFPN(body, return_nodes, [24, 40, 112, 960], out_channels=256)


def infer_backbone_feature_names(backbone, device, img_size=IMG_SIZE):
    was_training = backbone.training
    backbone.eval()
    backbone = backbone.to(device)

    with torch.no_grad():
        feats = backbone(torch.zeros(1, 3, img_size, img_size, device=device))

    if was_training:
        backbone.train()

    return list(feats.keys())


def make_anchor_generator(feature_names):
    n = len(feature_names)
    sizes = tuple((ANCHOR_BASE_SIZES[min(i, len(ANCHOR_BASE_SIZES) - 1)],) for i in range(n))
    ratios = tuple(ASPECT_RATIOS for _ in range(n))
    return AnchorGenerator(sizes=sizes, aspect_ratios=ratios)


def build_detector(model_key: str, device: torch.device):
    if model_key == "resnet50":
        backbone = build_resnet50_fpn_backbone()
        display_name = "FasterRCNN-ResNet50-FPN"
    elif model_key == "efficientnet_b0":
        backbone = build_efficientnet_b0_fpn_backbone()
        display_name = "FasterRCNN-EfficientNet-B0-FPN"
    elif model_key == "convnext_tiny":
        backbone = build_convnext_tiny_fpn_backbone()
        display_name = "FasterRCNN-ConvNeXt-Tiny-FPN"
    elif model_key == "mobilenet_v3_large":
        backbone = build_mobilenet_v3_large_fpn_backbone()
        display_name = "FasterRCNN-MobileNetV3-Large-FPN"
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    feature_names = infer_backbone_feature_names(backbone, device)
    anchor_generator = make_anchor_generator(feature_names)
    roi_feat_names = [x for x in feature_names if x != "pool"]

    roi_pooler = MultiScaleRoIAlign(
        featmap_names=roi_feat_names,
        output_size=7,
        sampling_ratio=2,
    )

    model = FasterRCNN(
        backbone=backbone,
        num_classes=NUM_CLASSES,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        min_size=IMG_SIZE,
        max_size=IMG_SIZE,
        box_score_thresh=BOX_SCORE_THRESH,
        box_nms_thresh=BOX_NMS_THRESH,
        box_detections_per_img=BOX_DETECTIONS_PER_IMG,
        rpn_pre_nms_top_n_train=2000,
        rpn_post_nms_top_n_train=1000,
        rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_test=300,
    )

    model.display_name = display_name
    return model


def load_detector(model_key: str, checkpoint_path: str | Path, device: torch.device):
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_detector(model_key, device)
    ckpt = torch.load(checkpoint_path, map_location=device)

    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()

    print(f"Loaded {model.display_name}")
    print(f"Checkpoint: {checkpoint_path}")
    if isinstance(ckpt, dict):
        print(f"Best epoch: {ckpt.get('epoch')}, official_score: {ckpt.get('official_score')}")

    return model