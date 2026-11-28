"""The Panda V2 encoder, for inference.

The first ``conv_stages`` of four stages are sparse convolutions, which preserve fine detail; in the other stages,
nearby points attend to each other in windows of ``window_size`` serialized points with 3D rotary positions. Between
stages, points are pooled into voxels ``strides`` times larger. The coarsest stage is returned as a Point: each pooled
Point keeps the finer one in ``pooling_parent`` and its cluster indices in ``pooling_inverse``, and ``Point.upcast()``
joins the four stages' features at each input point (1170 channels by default).

This is pimm's ``panda-encoder-v2m1`` without its training paths, with the same parameter names, so pimm exports load
strictly. The attention kernels come from ``pimm.ops``.
"""

import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F
from pimm.ops import serialized_attention
from pimm.ops.rope import rope_tables

from ..structure import Point

ORDERS = ("hilbert", "hilbert-trans", "z", "z-trans")


def pool(grid, batch, stride):
    """Voxels ``stride`` times larger, sorted by batch and position, and the voxel of each point.

    Coordinates are packed with the batch index into one int64 key, 16 bits per axis."""
    grid = torch.div(grid.long(), stride, rounding_mode="trunc")
    torch._assert_async(((grid >= 0) & (grid < 1 << 16)).all(), "grid coordinates must be in [0, 65536)")
    key = batch.long() << 48 | grid[:, 0] << 32 | grid[:, 1] << 16 | grid[:, 2]
    key, cluster = torch.unique(key, return_inverse=True)
    bits = (1 << 16) - 1
    return torch.stack([key >> 32 & bits, key >> 16 & bits, key & bits], 1), key >> 48, cluster


def window_indices(batch, size):
    """Split each event into windows of ``size`` points, shifting the final window to cover its end."""
    count = torch.bincount(batch)
    first = count.cumsum(0) - count  # each event's first serialized position
    width = count.clamp(max=size)
    per_event = (count + size - 1) // size
    first_window = per_event.cumsum(0) - per_event
    event = torch.repeat_interleave(per_event)  # the event of each window
    j = torch.arange(len(event), device=batch.device) - first_window[event]
    start = first[event] + torch.minimum(j * size, count[event] - width[event])
    offsets = F.pad(width[event].cumsum(0), (1, 0))
    index = torch.repeat_interleave(start - offsets[:-1], width[event])
    index += torch.arange(len(index), device=batch.device)
    t = torch.arange(len(batch), device=batch.device) - first[batch]
    window = first_window[batch] + torch.minimum(t // size, per_event[batch] - 1)
    where = offsets[window] + first[batch] + t - start[window]
    query_width = (count[event] - j * size).clamp(max=size)
    query_offsets = F.pad(query_width.cumsum(0), (1, 0)).int()
    return index, offsets.int(), where, query_offsets


def plan_attention(point, head_dim, window):
    """Window indices and rotary tables for the four point orders."""
    point.serialization(order=ORDERS)
    index, offsets, where, query_offsets = window_indices(point.batch, window)
    plans = []
    for order, inverse in zip(point.serialized_order, point.serialized_inverse):
        gather = order[index]
        cos, sin = rope_tables(point.grid_coord[gather], head_dim)
        plans.append((gather, where[inverse], cos, sin, query_offsets, offsets, window))
    return plans


class Attention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(channels, 3 * channels), nn.Linear(channels, channels)

    def forward(self, x, plan):
        qkv = self.qkv(x)
        with torch.autocast("cuda", enabled=False):
            out = serialized_attention(qkv, *plan, self.heads)
        return self.proj(out.to(x.dtype))


class AttnBlock(nn.Module):
    def __init__(self, channels, heads, order_index):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(channels), Attention(channels, heads)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels, 4 * channels), nn.GELU(), nn.Linear(4 * channels, channels))
        self.order_index = order_index

    def forward(self, x, plans):
        x = x + self.attn(self.norm1(x), plans[self.order_index])
        return x + self.mlp(self.norm2(x))


class ConvBlock(nn.Module):
    def __init__(self, channels, key):
        super().__init__()
        self.conv = spconv.SubMConv3d(channels, channels, 3, bias=True, indice_key=key)
        self.linear, self.norm = nn.Linear(channels, channels), nn.LayerNorm(channels)

    def forward(self, point):
        with torch.autocast("cuda", enabled=False):
            x = point.feat.float()
            point.sparse_conv_feat = self.conv(point.sparse_conv_feat.replace_feature(x))
            point.feat = (x + self.norm(self.linear(point.sparse_conv_feat.features))).to(point.feat.dtype)


class Pool(nn.Module):
    """Merge points in larger voxels with a projection, max pooling, BatchNorm and GELU."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.proj, self.norm = nn.Linear(cin, cout), nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)
        self.stride = stride

    def forward(self, point):
        if self.stride == 1 and "pooling_parent" in point.keys():  # a pooled level is unique and sorted
            grid, batch = point.grid_coord, point.batch
            cluster = torch.arange(len(grid), device=grid.device)
        else:
            grid, batch, cluster = pool(point.grid_coord, point.batch, self.stride)
        order = torch.argsort(cluster, stable=True)
        count = torch.bincount(cluster, minlength=len(grid))
        feat = torch.segment_reduce(self.proj(point.feat).index_select(0, order), "max", lengths=count)
        pooled = Point(
            feat=F.gelu(self.norm(feat)),
            grid_coord=grid,
            batch=batch,
            pooling_parent=point,
            pooling_inverse=cluster,
        )
        for key in ("coord", "origin_coord"):
            if key in point.keys():
                total = torch.segment_reduce(point[key].index_select(0, order), "sum", lengths=count)
                pooled[key] = total / count[:, None].to(total.dtype)
        return pooled


class PandaV2Encoder(nn.Module):
    """Return the coarsest stage's Point. Inputs hold ``feat``, ``coord`` and ``batch`` or ``offset``;
    ``grid_coord`` is computed with ``grid_size`` when absent."""

    def __init__(
        self,
        in_channels=4,
        grid_size=0.001,
        channels=(54, 108, 432, 576),
        depths=(3, 6, 12, 6),
        heads=(3, 6, 24, 32),
        strides=(2, 1, 4),
        window_size=1024,
        conv_stages=2,
    ):
        super().__init__()
        self.grid_size, self.window_size, self.conv_stages = grid_size, window_size, conv_stages
        self.head_dims = [c // h for c, h in zip(channels, heads)]
        self.stem = spconv.SubMConv3d(in_channels, channels[0], 5, padding=1, bias=False, indice_key="stem")
        self.stem_norm = nn.LayerNorm(channels[0])
        self.pools = nn.ModuleList(Pool(channels[s], channels[s + 1], stride) for s, stride in enumerate(strides))
        self.blocks = nn.ModuleList(
            nn.ModuleList(ConvBlock(channels[s], f"stage{s}") for _ in range(depth))
            if s < conv_stages
            else nn.ModuleList(AttnBlock(channels[s], heads[s], i % 4) for i in range(depth))
            for s, depth in enumerate(depths)
        )

    def forward(self, data_dict):
        point = data_dict if isinstance(data_dict, Point) else Point(data_dict)
        if "grid_coord" not in point.keys():
            coord = point.coord.float()
            point.grid_coord = torch.div(coord - coord.min(0).values, self.grid_size, rounding_mode="trunc").long()
        point.sparsify()
        point.feat = F.gelu(self.stem_norm(self.stem(point.sparse_conv_feat).features))
        for s, blocks in enumerate(self.blocks):
            if s > 0:
                point = self.pools[s - 1](point)
            if s < self.conv_stages:
                point.sparsify()
                for block in blocks:
                    block(point)
            else:
                plans = plan_attention(point, self.head_dims[s], self.window_size)
                for block in blocks:
                    point.feat = block(point.feat, plans)
        return point
