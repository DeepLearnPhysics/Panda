"""The Panda V2 instance detector, for inference.

A query decoder reads the encoder's features at every voxel: each of three blocks predicts a mask per query from the
queries, attends from the queries to the voxels with that mask as an additive bias (Mask2Former), then among the
queries. Each label (e.g. LArTPC interactions and particles) owns a slice of the queries, a class head and,
optionally, a per-voxel stuff head and query heads (regressions such as a ring's momentum, or extra classes).
``postprocess`` turns the outputs into instances: exclusive ones by matrix NMS and greedy assignment, or, for an
``overlap`` label (Cherenkov rings), one thresholded mask per kept query.

This is pimm's ``panda-detector-v2m1`` without its losses and training paths, with the same parameter names, so pimm
exports load strictly. The attention kernels come from ``pimm.ops``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pimm.ops import varlen_attention
from pimm.ops.attention import get_attention_backend

from ..structure import Point

PLACEMENTS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]  # voxel-grid offsets
DECODING = {
    "panda_v1": dict(conf_threshold=0.5, rank_by_class_score=False, argmax_fill_min_prob=None),
    "panda_v2": dict(conf_threshold=0.3, rank_by_class_score=True, argmax_fill_min_prob=0.1),
    "wc": dict(conf_threshold=0.65, rank_by_class_score=True, argmax_fill_min_prob=None),
}
# query-head settings that only the losses read
HEAD_TRAINING_KEYS = {"target_key", "valid_key", "criterion", "loss_weight", "aggregation", "required"}


def counts(offset):
    return torch.diff(offset, prepend=offset.new_zeros(1)).long()


def attend(layer, q, k, v, cu_q, cu_k, max_q, max_k, attn_mask=None):
    """Attention on ``[rows, heads, dim]`` inputs, as ``[rows, channels]``: FlashAttention (or the masked Triton
    kernel) in the autocast dtype, bf16 without autocast, for the ``"flash"`` backend; PyTorch's in the inputs'
    dtype, fp32 with ``upcast_attention``, for ``"torch"``."""
    if get_attention_backend() == "flash":
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.bfloat16
    else:
        dtype = torch.float32 if layer.upcast_attention else q.dtype
    out = varlen_attention(q.to(dtype), k.to(dtype), v.to(dtype), cu_q, cu_k, int(max_q), int(max_k),
                           softmax_scale=layer.scale, attn_mask=attn_mask)
    return out.reshape(len(out), -1).to(q.dtype)


class MLP(nn.Module):
    def __init__(self, cin, hidden, cout):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(cin, hidden), nn.GELU(), nn.Linear(hidden, cout)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SelfAttention(nn.Module):
    def __init__(self, channels, heads, qkv_bias, qk_scale, upcast_attention):
        super().__init__()
        self.channels, self.heads, self.upcast_attention = channels, heads, upcast_attention
        self.scale = qk_scale or (channels // heads) ** -0.5
        self.q = nn.Linear(channels, channels, bias=qkv_bias)
        self.kv = nn.Linear(channels, 2 * channels, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x, pos, cu, max_len):
        c, shape = self.channels, (-1, self.heads, self.channels // self.heads)
        bias = self.kv.bias
        q = self.q(x + pos)
        k = F.linear(x + pos, self.kv.weight[:c], None if bias is None else bias[:c])
        v = F.linear(x, self.kv.weight[c:], None if bias is None else bias[c:])
        return self.proj(attend(self, q.reshape(shape), k.reshape(shape), v.reshape(shape), cu, cu, max_len, max_len))


class CrossAttention(nn.Module):
    def __init__(self, channels, heads, qkv_bias, qk_scale, upcast_attention):
        super().__init__()
        self.channels, self.heads, self.upcast_attention = channels, heads, upcast_attention
        self.scale = qk_scale or (channels // heads) ** -0.5
        self.q_proj = nn.Linear(channels, channels, bias=qkv_bias)
        self.k_proj = nn.Linear(channels, channels, bias=qkv_bias)
        self.v_proj = nn.Linear(channels, channels, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)

    def forward(self, q, k, v, cu_q, cu_k, max_q, max_k, attn_mask):
        shape = (-1, self.heads, self.channels // self.heads)
        q, k, v = self.q_proj(q).reshape(shape), self.k_proj(k).reshape(shape), self.v_proj(v).reshape(shape)
        return self.proj(attend(self, q, k, v, cu_q, cu_k, max_q, max_k, attn_mask))


class Block(nn.Module):
    """Mask prediction, masked cross-attention to the voxels, self-attention among the queries, MLP."""

    def __init__(self, channels, heads, mlp_ratio, qkv_bias, qk_scale, upcast_attention):
        super().__init__()
        self.norm1, self.norm_kv, self.norm2, self.norm3 = (nn.LayerNorm(channels) for _ in range(4))
        self.self_attn = SelfAttention(channels, heads, qkv_bias, qk_scale, upcast_attention)
        self.cross_attn = CrossAttention(channels, heads, qkv_bias, qk_scale, upcast_attention)
        self.mlp = MLP(channels, int(channels * mlp_ratio), channels)
        self.mask_mlp = MLP(channels, channels, channels)

    def forward(self, q, kv, cu_q, cu_kv, max_q, max_kv, pos_q, pos_k):
        kv = self.norm_kv(kv.float()).to(kv.dtype)
        mask_embed = self.mask_mlp(q)
        mask_logits = torch.matmul(kv, mask_embed.t()).t()  # [queries, voxels]
        bias = torch.log(torch.sigmoid(mask_logits) + 1e-6)  # bounded: never -inf
        qb, kb = cu_q.tolist(), cu_kv.tolist()
        bias = torch.cat([bias[a:b, c:d].flatten() for a, b, c, d in zip(qb, qb[1:], kb, kb[1:])])  # jagged

        shortcut = q
        q = self.cross_attn(self.norm1(q.float()).to(q.dtype) + pos_q, kv + pos_k if pos_k is not None else kv,
                            kv, cu_q, cu_kv, max_q, max_kv, bias)
        q += shortcut  # in place: keeps the attention output's dtype under autocast
        q = q + self.self_attn(self.norm2(q.float()).to(q.dtype), pos_q, cu_q, max_q)
        q = q + self.mlp(self.norm3(q.float()).to(q.dtype))
        return q, mask_logits


def select(value, labels, label, idx, default):
    """A per-label setting given once for all labels, per label as a dict, or as a list in label order."""
    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(label, default)
    if isinstance(value, (list, tuple)) and len(value) == len(labels):
        return value[idx]
    return value


def query_heads(heads):
    """Name, output width and squeeze of each query head: ``continuous`` (``dim``, default 1) or ``categorical``
    (``num_classes`` logits)."""
    out = []
    for head in heads or []:
        unknown = set(head) - {"name", "kind", "dim", "num_classes", "squeeze"} - HEAD_TRAINING_KEYS
        if unknown:
            raise ValueError(f"query head {head.get('name')!r}: unsupported keys {sorted(unknown)}")
        kind = head.get("kind", "continuous")
        if kind == "continuous":
            dim = int(head.get("dim", 1))
            out.append(dict(name=head["name"], dim=dim, squeeze=head.get("squeeze", dim == 1)))
        elif kind == "categorical":
            out.append(dict(name=head["name"], dim=int(head["num_classes"]), squeeze=head.get("squeeze", False)))
        else:
            raise ValueError(f"query head {head['name']!r}: kind must be 'continuous' or 'categorical', got {kind!r}")
    if len({h["name"] for h in out}) != len(out):
        raise ValueError(f"duplicate query head names: {[h['name'] for h in out]}")
    return out


def label_specs(labels, label_configs, num_queries, num_classes, stuff_classes, use_stuff_head, overlap):
    specs = {}
    for idx, label in enumerate(labels):
        cfg = dict(label_configs.get(label, {}))
        stuff = cfg.get("stuff_classes", [])
        if isinstance(stuff_classes, dict):
            stuff = stuff_classes.get(label, stuff)
        elif isinstance(stuff_classes, (list, tuple)) and len(stuff_classes) == len(labels) and all(
            isinstance(s, (list, tuple, set)) for s in stuff_classes
        ):
            stuff = stuff_classes[idx]
        elif stuff_classes is not None:
            stuff = stuff_classes
        classes = select(num_classes, labels, label, idx, cfg.get("num_classes"))
        if classes is None:
            raise ValueError(f"num_classes is required for label {label!r}")
        specs[label] = dict(
            num_queries=int(select(num_queries, labels, label, idx, cfg.get("num_queries", 32))),
            num_classes=int(classes),
            stuff_classes=list(stuff or []),
            stuff_class_label=cfg.get("stuff_class_label"),
            use_stuff_head=bool(select(use_stuff_head, labels, label, idx, True)),
            overlap=bool(select(overlap, labels, label, idx, cfg.get("overlap", False))),
            query_heads=query_heads(cfg.get("query_heads")),
        )
    return specs


class Decoder(nn.Module):
    """Queries of all labels decoded together; each label's heads read its slice."""

    def __init__(self, specs, full_in_channels, hidden_channels, num_heads, depth, mlp_ratio, qkv_bias, qk_scale,
                 upcast_attention, pos_emb, center_pos_k, mlp_point_proj):
        super().__init__()
        self.specs, self.center_pos_k, self.channels = specs, center_pos_k, hidden_channels
        self.slices, start = {}, 0
        for label, spec in specs.items():
            self.slices[label] = (start, start + spec["num_queries"])
            start += spec["num_queries"]
        self.total_queries = start
        c = hidden_channels
        self.query_feat, self.query_embed = nn.Embedding(start, c), nn.Embedding(start, c)
        self.pos_emb = nn.Sequential(nn.Linear(3, c), nn.GELU(), nn.Linear(c, c)) if pos_emb else None
        self.blocks = nn.ModuleList(
            Block(c, num_heads, mlp_ratio, qkv_bias, qk_scale, upcast_attention) for _ in range(depth)
        )
        self.final_norm = nn.LayerNorm(c)
        self.full_point_proj = MLP(full_in_channels, c, c) if mlp_point_proj else nn.Linear(full_in_channels, c)
        self.cls_pred_by_label = nn.ModuleDict()
        self.stuff_head_by_label = nn.ModuleDict()
        self.head_by_key = nn.ModuleDict()
        for label, spec in specs.items():
            classes = spec["num_classes"] + 1  # + no object
            self.cls_pred_by_label[label] = MLP(c, c, classes) if mlp_point_proj else nn.Linear(c, classes)
            if spec["use_stuff_head"]:
                self.stuff_head_by_label[label] = nn.Sequential(
                    nn.Linear(full_in_channels, c), nn.ReLU(), nn.Linear(c, 1)
                )
            for head in spec["query_heads"]:
                self.head_by_key[self.head_key(label, head["name"])] = MLP(c, c, head["dim"])

    @staticmethod
    def head_key(label, name):
        return f"{label}__{name}".replace(".", "_").replace("/", "_")

    def positions(self, point):
        """Positional keys of the voxels, with each event's mean removed under ``center_pos_k`` (in fp32, which
        keeps them stable in half precision)."""
        if self.pos_emb is None:
            return None
        if not self.center_pos_k:
            return self.pos_emb(point.coord)
        with torch.autocast(point.coord.device.type, enabled=False):
            pos = self.pos_emb(point.coord.float())
        n = counts(point.offset)
        event = torch.repeat_interleave(torch.arange(len(n), device=pos.device), n)
        mean = pos.new_zeros(len(n), pos.shape[1]).index_add_(0, event, pos) / n[:, None]
        return pos - mean[event]

    def forward(self, point):
        """Per label: per-event mask logits ``pred_masks`` [queries, voxels] and class logits ``pred_logits``
        [queries, classes + 1], per-voxel class logits ``seg_logits``, ``pred_<head>`` per query head, and
        per-voxel ``stuff_logits`` and ``stuff_probs`` with a stuff head."""
        kv = self.full_point_proj(point.feat)
        pos_k = self.positions(point)
        batch, n = len(point.offset), counts(point.offset)
        cu_kv = torch.cat([point.offset.new_zeros(1), point.offset]).int()
        cu_q = torch.arange(batch + 1, device=kv.device, dtype=torch.int32) * self.total_queries
        q = self.query_feat.weight.unsqueeze(0).repeat(batch, 1, 1).reshape(-1, self.channels)
        pos_q = self.query_embed.weight.unsqueeze(0).repeat(batch, 1, 1).reshape(-1, self.channels)
        max_kv = cu_kv.diff().max()
        dtype = q.dtype  # the queries' dtype sets the residual and mask precision under autocast
        for block in self.blocks:
            q, mask_logits = block(q, kv, cu_q, cu_kv, self.total_queries, max_kv, pos_q, pos_k)
            q, mask_logits = q.to(dtype), mask_logits.to(dtype)
        q = self.final_norm(q)

        voxel_start = torch.cat([n.new_zeros(1), point.offset]).tolist()
        outputs = {}
        for label, spec in self.specs.items():
            first, last = self.slices[label]
            queries = [slice(b * self.total_queries + first, b * self.total_queries + last) for b in range(batch)]
            voxels = [slice(voxel_start[b], voxel_start[b + 1]) for b in range(batch)]
            cls = self.cls_pred_by_label[label](q)
            out = dict(
                pred_masks=[mask_logits[qs, vs].contiguous() for qs, vs in zip(queries, voxels)],
                pred_logits=[cls[qs].contiguous() for qs in queries],
            )
            c = spec["num_classes"]
            out["seg_logits"] = torch.cat([
                torch.logsumexp(m.transpose(0, 1).unsqueeze(-1) + l[:, :c].unsqueeze(0), dim=1)
                if len(m) else m.new_zeros((m.shape[1], c))
                for m, l in zip(out["pred_masks"], out["pred_logits"])
            ])
            regression = {}
            for head in spec["query_heads"]:
                pred = self.head_by_key[self.head_key(label, head["name"])](q)
                if head["squeeze"] and pred.shape[-1] == 1:
                    pred = pred.squeeze(-1)
                regression[head["name"]] = [pred[qs].contiguous() for qs in queries]
                out[f"pred_{head['name']}"] = regression[head["name"]]
            if regression:
                out["pred_regression"] = regression
            if label in self.stuff_head_by_label:
                out["stuff_logits"] = self.stuff_head_by_label[label](point.feat).squeeze(-1)
                out["stuff_probs"] = out["stuff_logits"].sigmoid()
            outputs[label] = out
        return outputs


class PandaV2Detector(nn.Module):
    """Encoder and query decoder. The input is a batch of the detector's evaluation transform (``coord``,
    ``grid_coord``, ``feat``, ``offset``); the output holds ``outputs_by_label`` (``Decoder.forward``) and
    ``point_counts``, the voxels per event. ``average_placements`` (an attribute) averages the encoder's features
    over the 8 placements of the voxel grid, shifted by 0 or 1 voxel along each axis, as the LArTPC results do.
    ``decoding`` picks the ``postprocess`` preset: ``panda_v2``, ``panda_v1`` or ``wc``."""

    def __init__(
        self,
        backbone,
        full_in_channels,
        hidden_channels,
        num_heads,
        labels=("particle",),
        num_queries=None,
        num_classes=None,
        label_configs=None,
        overlap=None,
        eval_label=None,
        depth=3,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        layer_scale=None,
        upcast_attention=False,
        pos_emb=True,
        center_pos_k=False,
        use_stuff_head=False,
        stuff_classes=None,
        mlp_point_proj=False,
        stuff_threshold=0.5,
        mask_threshold=0.5,
        conf_threshold=None,
        nms_kernel="gaussian",
        nms_sigma=2.0,
        nms_pre=-1,
        nms_max=-1,
        min_points=2,
        average_placements=False,
        decoding="panda_v2",
    ):
        super().__init__()
        if layer_scale is not None:
            raise ValueError("layer_scale is not supported: the Panda V2 exports have none")
        self.labels = (labels,) if isinstance(labels, str) else tuple(labels)
        self.specs = label_specs(self.labels, label_configs or {}, num_queries, num_classes, stuff_classes,
                                 use_stuff_head, overlap)
        self.eval_label = eval_label or self.labels[-1]
        if self.eval_label not in self.specs:
            raise ValueError(f"eval_label={self.eval_label!r} must be one of {self.labels}")
        if decoding not in DECODING:
            raise ValueError(f"unknown decoding {decoding!r}; choose from {sorted(DECODING)}")
        self.backbone = backbone
        self.decoder = Decoder(self.specs, full_in_channels, hidden_channels, num_heads, depth, mlp_ratio, qkv_bias,
                               qk_scale, upcast_attention, pos_emb, center_pos_k, mlp_point_proj)
        self.average_placements = average_placements
        self.decoding = decoding
        self.postprocess_cfg = dict(
            stuff_threshold=stuff_threshold,
            mask_threshold=mask_threshold,
            conf_threshold=DECODING[decoding]["conf_threshold"] if conf_threshold is None else conf_threshold,
            nms_kernel=nms_kernel,
            nms_sigma=nms_sigma,
            nms_pre=nms_pre,
            nms_max=nms_max,
            min_points=min_points,
            rank_by_class_score=DECODING[decoding]["rank_by_class_score"],
            argmax_fill_min_prob=DECODING[decoding]["argmax_fill_min_prob"],
        )

    def forward(self, input_dict):
        point = self.backbone(Point(input_dict)).upcast()
        if self.average_placements:
            # shifted grids move the pooling boundaries; the voxels keep their order
            grid = input_dict["grid_coord"]
            for shift in PLACEMENTS[1:]:
                shifted = dict(input_dict, grid_coord=grid + grid.new_tensor(shift))
                point.feat = point.feat + self.backbone(Point(shifted)).upcast().feat
            point.feat = point.feat / len(PLACEMENTS)
        return dict(outputs_by_label=self.decoder(point), point_counts=counts(point.offset))

    @torch.no_grad()
    def postprocess(self, output, label=None, decoding=None, dedup_iou=None, **overrides):
        """Instances of ``label`` (default ``eval_label``) from ``forward``'s output, with the model's ``decoding``
        preset or another one, and any of ``postprocess_cfg``'s settings overridden (plus ``background_class_label``,
        the class of unassigned voxels, default -1). An exclusive label returns per-voxel ``instance_labels``
        (-1 unassigned), ``class_labels``, ``confidences``, ``query_labels`` and ``pred_<head>``, concatenated over
        events; an overlap label returns per event a list of instances (``nms_overlap_instances``). ``dedup_iou``
        sets the overlap duplicate removal (1.0 turns it off; ``wc`` decoding turns it off)."""
        label = label or self.eval_label
        spec = self.specs[label]
        decoding = decoding or self.decoding
        if decoding not in DECODING:
            raise ValueError(f"unknown decoding {decoding!r}; choose from {sorted(DECODING)}")
        unknown = set(overrides) - set(self.postprocess_cfg) - {"background_class_label"}
        if unknown:
            raise TypeError(f"unknown postprocess settings {sorted(unknown)}")
        cfg = dict(self.postprocess_cfg)
        if decoding != self.decoding:
            cfg.update(DECODING[decoding])
        cfg.update({k: v for k, v in overrides.items() if v is not None})
        out = output["outputs_by_label"][label]
        if spec["overlap"]:
            cfg["dedup_iou"] = 1.0 if decoding == "wc" else 0.9
            if dedup_iou is not None:
                cfg["dedup_iou"] = dedup_iou
            return postprocess_overlap_batch(
                out["pred_masks"], out["pred_logits"], spec["num_classes"], out.get("pred_regression"),
                conf_threshold=cfg["conf_threshold"], mask_threshold=cfg["mask_threshold"],
                min_points=cfg["min_points"], dedup_iou=cfg["dedup_iou"],
                min_eg_points=50 if decoding == "wc" else None,
            )
        return postprocess_batch(
            out["pred_masks"], out["pred_logits"], out.get("stuff_probs"), out.get("pred_regression"),
            output["point_counts"], spec["stuff_classes"],
            stuff_class_label=spec["stuff_class_label"] if decoding == "panda_v2" else None, **cfg,
        )


# Matrix NMS follows SOLOv2 (github.com/WXinlong/SOLO).
def mask_matrix_nms(masks, labels, scores, filter_thr, nms_pre, max_num, kernel, sigma):
    """Decay each mask's score by its IoU with higher-scored masks of the same class; returns the scores, labels
    and masks above ``filter_thr``, by score, and their indices in the input."""
    if len(labels) == 0:
        return scores.new_zeros(0), labels.new_zeros(0), masks.new_zeros(0, masks.shape[-1]), labels.new_zeros(0)
    mask_area = masks.sum(1).float()
    scores, keep_inds = torch.sort(scores, descending=True)
    if nms_pre > 0 and len(keep_inds) > nms_pre:
        keep_inds, scores = keep_inds[:nms_pre], scores[:nms_pre]
    masks, mask_area, labels = masks[keep_inds], mask_area[keep_inds], labels[keep_inds]
    n = len(labels)
    flat = masks.reshape(n, -1).float()
    inter = torch.mm(flat, flat.t())
    area = mask_area.unsqueeze(0).expand(n, n)
    iou = (inter / (area + area.t() - inter).clamp(min=1e-6)).triu(diagonal=1)
    same = labels.unsqueeze(0).expand(n, n)
    same = (same == same.t()).triu(diagonal=1)
    decay_iou = iou * same
    compensate_iou = decay_iou.max(0)[0].unsqueeze(0).expand(n, n).t()
    if kernel == "gaussian":
        decay = torch.exp(-sigma * decay_iou**2) / torch.exp(-sigma * compensate_iou**2).clamp(min=1e-6)
    elif kernel == "linear":
        decay = (1 - decay_iou) / (1 - compensate_iou).clamp(min=1e-6)
    else:
        raise ValueError(f"unknown NMS kernel {kernel!r}")
    scores = scores * decay.min(0)[0]
    if filter_thr > 0:
        keep = scores >= filter_thr
        if not keep.any():
            return scores.new_zeros(0), labels.new_zeros(0), masks.new_zeros(0, masks.shape[-1]), labels.new_zeros(0)
        keep_inds, masks, scores, labels = keep_inds[keep], masks[keep], scores[keep], labels[keep]
    scores, order = torch.sort(scores, descending=True)
    keep_inds = keep_inds[order]
    if max_num > 0 and len(order) > max_num:
        order, keep_inds, scores = order[:max_num], keep_inds[:max_num], scores[:max_num]
    return scores, labels[order], masks[order], keep_inds


def postprocess_panoptic(query_masks, query_classes, num_points, stuff_probs, pred_regression, stuff_classes,
                         stuff_threshold, mask_threshold, conf_threshold, nms_kernel, nms_sigma, nms_pre, nms_max,
                         min_points, rank_by_class_score, argmax_fill_min_prob, stuff_class_label,
                         background_class_label=-1):
    """One event's exclusive instances. Queries predicting no object or a stuff class, scoring below
    ``conf_threshold`` or with fewer than ``min_points`` voxels are dropped; the rest are scored by class
    probability times mean mask probability, decayed by matrix NMS, and assigned voxels greedily by score.
    ``rank_by_class_score`` scores a query by its most likely real class (Mask2Former), so a query whose no-object
    probability is the largest can still pass; ``argmax_fill_min_prob`` then gives each unassigned voxel to the
    kept query with the highest mask probability, if at least that. Voxels with stuff probability at least
    ``stuff_threshold`` are unassigned, with class ``stuff_class_label`` when given."""
    device = query_masks.device
    num_classes = query_classes.shape[1] - 1
    mask_sigmoid = query_masks.sigmoid()
    masks = mask_sigmoid > mask_threshold
    if stuff_probs is not None:
        masks = masks & (stuff_probs < stuff_threshold).unsqueeze(0)
    probs = torch.softmax(query_classes, dim=-1)
    if rank_by_class_score:
        scores, labels = probs[:, :num_classes].max(dim=-1)
    else:
        labels, scores = probs.argmax(dim=-1), probs.max(dim=-1).values
    keep = labels != num_classes
    if stuff_classes:
        keep = keep & ~torch.isin(labels, labels.new_tensor(list(stuff_classes)))
    keep = keep & (scores >= conf_threshold) & (masks.sum(dim=1) >= min_points)

    instance = torch.full((num_points,), -1, dtype=torch.long, device=device)
    classes = torch.full((num_points,), background_class_label, dtype=torch.long, device=device)
    confidence = torch.zeros(num_points, dtype=torch.float, device=device)
    query = torch.full((num_points,), -1, dtype=torch.long, device=device)
    regression = {name: values.float() for name, values in (pred_regression or {}).items()}
    per_point = {
        name: torch.full((num_points, *values.shape[1:]), float("nan"), device=device)
        for name, values in regression.items()
    }
    if keep.any():
        sel_query = torch.arange(len(query_classes), device=device)[keep]
        sel_masks = masks[keep]
        sel_regression = {name: values[keep] for name, values in regression.items()}
        mask_conf = (mask_sigmoid[keep] * sel_masks.float()).sum(dim=1) / sel_masks.sum(dim=1).float().clamp(min=1)
        nms_scores, nms_labels, nms_masks, nms_inds = mask_matrix_nms(
            sel_masks, labels[keep], mask_conf * scores[keep], conf_threshold, nms_pre, nms_max, nms_kernel, nms_sigma
        )
        taken = torch.zeros(num_points, dtype=torch.bool, device=device)
        for i in range(len(nms_masks)):
            unique = nms_masks[i] & ~taken
            if not nms_masks[i].any() or unique.sum().item() < min_points:
                continue
            instance[unique] = i + 1
            classes[unique] = nms_labels[i]
            confidence[unique] = nms_scores[i]
            query[unique] = sel_query[nms_inds[i]]
            for name, values in sel_regression.items():
                per_point[name][unique] = values[nms_inds[i]]
            taken = taken | unique

    if stuff_probs is not None:
        stuff = stuff_probs >= stuff_threshold
        instance[stuff], classes[stuff], query[stuff] = -1, background_class_label, -1
        confidence[stuff] = stuff_probs[stuff].to(confidence.dtype)
        for values in per_point.values():
            values[stuff] = float("nan")
    if argmax_fill_min_prob is not None:
        fill_masks = query_masks
        if stuff_probs is not None:
            fill_masks = fill_masks.masked_fill(stuff_probs >= stuff_threshold, float("-inf"))
        instance, classes = argmax_fill(instance, classes, query, fill_masks, argmax_fill_min_prob)
    if stuff_probs is not None and stuff_class_label is not None:
        classes[stuff_probs >= stuff_threshold] = stuff_class_label
    return dict(instance_labels=instance, class_labels=classes, confidences=confidence, query_labels=query,
                **{f"pred_{name}": values for name, values in per_point.items()})


def argmax_fill(instance, classes, query, mask_logits, min_prob):
    """Give each unassigned voxel the instance and class of the kept query with the highest mask probability."""
    instance, classes = instance.clone(), classes.clone()
    kept = torch.unique(query[query >= 0])
    if len(kept) == 0:
        return instance, classes
    first_voxel = torch.stack([torch.nonzero(query == q)[0, 0] for q in kept])
    best_prob, best = mask_logits[kept].float().sigmoid().max(dim=0)
    fill = (instance < 0) & (best_prob >= min_prob)
    instance[fill] = instance[first_voxel[best[fill]]]
    classes[fill] = classes[first_voxel[best[fill]]]
    return instance, classes


def postprocess_batch(pred_masks, pred_logits, stuff_probs, pred_regression, point_counts, stuff_classes, **cfg):
    """``postprocess_panoptic`` per event, concatenated, with instance ids unique across the batch."""
    voxel_start = torch.cat([point_counts.new_zeros(1), point_counts.cumsum(dim=0)]).tolist()
    results, offset = [], 0
    for b in range(len(pred_masks)):
        result = postprocess_panoptic(
            pred_masks[b], pred_logits[b], pred_masks[b].shape[1],
            None if stuff_probs is None else stuff_probs[voxel_start[b] : voxel_start[b + 1]],
            {name: values[b] for name, values in (pred_regression or {}).items()},
            stuff_classes, **cfg,
        )
        instance = result["instance_labels"]
        valid = instance >= 0
        if valid.any():
            instance[valid] += offset
            offset = instance.max().item() + 1
        results.append(result)
    return {key: torch.cat([r[key] for r in results]) for key in results[0]}


def postprocess_overlap_batch(pred_masks, pred_logits, num_classes, pred_regression, conf_threshold,
                              mask_threshold, min_points, dedup_iou, min_eg_points):
    """Overlapping instances per event: each query whose top real-class probability exceeds ``conf_threshold`` and
    whose mask has at least ``min_points`` voxels above ``mask_threshold`` (``min_eg_points`` for classes 0 and 1,
    electrons and gammas, when given) is an instance of its own. Each is a dict of ``query``, ``mask`` (bool, CPU),
    ``score``, ``pid``, ``cls_probs`` and one entry per query head, ordered by score after
    ``nms_overlap_instances``."""
    events = []
    for b in range(len(pred_masks)):
        probs = pred_logits[b].float().softmax(-1)
        scores, labels = probs[:, :num_classes].max(-1)
        prob_mask = pred_masks[b].float().sigmoid()
        regression = {name: values[b] for name, values in (pred_regression or {}).items()}
        rings = []
        for q in (scores > conf_threshold).nonzero(as_tuple=True)[0].tolist():
            m = prob_mask[q] > mask_threshold
            needed = min_eg_points if min_eg_points is not None and int(labels[q]) in (0, 1) else min_points
            if int(m.sum()) < needed:
                continue
            ring = dict(query=q, mask=m.cpu(), score=float(scores[q]), pid=int(labels[q]),
                        cls_probs=probs[q, :num_classes].cpu())
            ring.update({name: values[q].float().cpu() for name, values in regression.items()})
            rings.append(ring)
        events.append(nms_overlap_instances(rings, dedup_iou))
    return events


def nms_overlap_instances(rings, iou_threshold):
    """Greedy by score: drop an instance whose mask IoU with a kept one of the same class is at least
    ``iou_threshold`` (1 or more keeps all)."""
    rings = sorted(rings, key=lambda r: r["score"], reverse=True)
    if iou_threshold >= 1.0:
        return rings
    kept = []
    for r in rings:
        if not any(r["pid"] == k["pid"] and mask_iou(r["mask"], k["mask"]) >= iou_threshold for k in kept):
            kept.append(r)
    return kept


def mask_iou(a, b):
    inter = (a & b).sum().item()
    return inter / (a | b).sum().item() if inter else 0.0
