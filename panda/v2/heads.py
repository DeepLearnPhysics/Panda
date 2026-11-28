"""Panda V2 semantic segmentation and event classification, for inference.

pimm's ``DefaultSegmentorV2`` and ``EventClassifier`` (mean pooling) without their losses, with the same parameter
names, so pimm exports load strictly. Both read the encoder's features at the voxels (``Point.upcast``).
"""

import torch
import torch.nn as nn

from ..structure import Point


def counts(offset):
    return torch.diff(offset, prepend=offset.new_zeros(1)).long()


class Segmentor(nn.Module):
    """Per-point class logits from a linear or MLP head on the encoder's features, or several heads on the same
    features (``heads``: ``{name: dict(num_classes=..., mlp=...)}``). The output holds ``seg_logits`` at the original
    points (a dict by head name with ``heads``) and their ``offset``; the batch needs ``inverse`` and
    ``origin_offset`` from the detector's evaluation transform."""

    def __init__(self, num_classes, backbone_out_channels, backbone, mlp_head=False, mlp_hidden_channels=None,
                 heads=None):
        super().__init__()
        hidden = backbone_out_channels // 2 if mlp_hidden_channels is None else int(mlp_hidden_channels)

        def head(classes, mlp):
            if not mlp:
                return nn.Linear(backbone_out_channels, classes) if classes > 0 else nn.Identity()
            return nn.Sequential(nn.Linear(backbone_out_channels, hidden), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                 nn.Linear(hidden, classes))

        self.heads = heads  # each head's ``label`` and ``criteria`` are for training
        self.seg_head = (
            nn.ModuleDict({key: head(spec["num_classes"], spec.get("mlp", mlp_head)) for key, spec in heads.items()})
            if heads else head(num_classes, mlp_head)
        )
        self.backbone = backbone

    def forward(self, input_dict):
        feat = self.backbone(Point(input_dict)).upcast().feat
        offset, origin_offset = input_dict["offset"], input_dict["origin_offset"]
        # each original point's voxel: its event's first voxel plus its index within the event
        voxel = input_dict["inverse"] + (offset - counts(offset)).repeat_interleave(counts(origin_offset))
        if self.heads:
            logits = {key: self.seg_head[key](feat)[voxel] for key in self.heads}
        else:
            logits = self.seg_head(feat)[voxel]
        return dict(seg_logits=logits, offset=origin_offset)


class EventClassifier(nn.Module):
    """Event logits ``cls_logits`` from a linear head on the mean of the encoder's features over each event's voxels."""

    def __init__(self, num_classes, backbone_out_channels, backbone, pool="mean"):
        super().__init__()
        if pool != "mean":
            raise ValueError(f"only mean pooling is supported, got pool={pool!r}")
        self.backbone = backbone
        self.cls_head = nn.Linear(backbone_out_channels, num_classes)

    def forward(self, input_dict):
        point = self.backbone(Point(input_dict)).upcast()
        feat, batch = point.feat.float(), point.batch
        n = int(batch.max().item()) + 1
        count = feat.new_zeros(n).scatter_add_(0, batch, feat.new_ones(len(batch))).clamp_(min=1)
        pooled = feat.new_zeros(n, feat.shape[1]).scatter_add_(0, batch[:, None].expand_as(feat), feat) / count[:, None]
        return dict(cls_logits=self.cls_head(pooled))
