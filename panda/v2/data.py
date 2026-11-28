"""Panda V2 datasets and evaluation transforms, one per detector.

Each dataset downloads its Hugging Face mirror on first use and returns raw events: ``coord``, ``energy`` (and, for
the water Cherenkov detector, PMT times and hit flags) with their labels. Each transform is the evaluation pipeline
that the detector's Panda V2 models were trained with; apply it before calling a model. The readers and transforms
are pimm's, with the paper's settings.
"""

import copy
import os
import tarfile

from huggingface_hub import snapshot_download
from pimm.datasets import NEXTH5Dataset, PILArNetH5Dataset, TPCpp10MDataset as _TPCpp10M, WANDRingSitesDataset
from pimm.datasets.transform import Compose

from ..hf import download_pilarnet

CACHE = os.path.expanduser("~/.cache/panda/data")

LARTPC_LABELS = ["segment_pid", "segment_interaction", "instance_particle", "instance_interaction"]
SPHENIX_LABELS = ["segment_pid", "instance_particle", "segment_motif"]

TRANSFORMS = {
    "lartpc": [
        dict(type="NormalizeCoord", center=[384.0, 384.0, 384.0], scale=665.1075101064489),
        dict(type="Copy", keys_dict={key: f"origin_{key}" for key in LARTPC_LABELS}),
        dict(type="GridSample", grid_size=0.001, hash_type="fnv", mode="deterministic", return_grid_coord=True,
             return_inverse=True, sum_keys=["energy"]),
        dict(type="LogTransform", min_val=0.01, max_val=20.0, keys=["energy"]),
        dict(type="ToTensor"),
        dict(type="Collect", keys=["coord", "grid_coord", "name", "inverse", *LARTPC_LABELS,
                                   *(f"origin_{key}" for key in LARTPC_LABELS)], feat_keys=["coord", "energy"]),
    ],
    "lartpc-semseg": [
        dict(type="NormalizeCoord", center=[384.0, 384.0, 384.0], scale=665.1075101064489),
        dict(type="JointLabel", keys=["segment_motif", "segment_pid"],  # 8 motif x PID classes
             combinations=[[0, 0], [0, 1], [1, 2], [1, 3], [1, 4], [2, 1], [3, 1], [4, 5]], ignore_index=-1),
        dict(type="Copy", keys_dict={"segment": "origin_segment", "segment_motif": "origin_segment_motif"}),
        dict(type="GridSample", grid_size=0.001, hash_type="fnv", mode="deterministic", return_grid_coord=True,
             sum_keys=["energy"], return_inverse=True),
        dict(type="LogTransform", min_val=0.01, max_val=20.0, keys=["energy"]),
        dict(type="ToTensor"),
        dict(type="Collect", keys=["coord", "grid_coord", "segment", "origin_segment", "origin_segment_motif", "inverse"],
             feat_keys=["coord", "energy"], offset_keys_dict=dict(offset="coord", origin_offset="inverse")),
    ],
    "sphenix": [
        dict(type="NormalizeCoord", center=[0.0, 0.0, 0.0], scale=180.0),
        dict(type="Copy", keys_dict={key: f"origin_{key}" for key in SPHENIX_LABELS}),
        dict(type="GridSample", grid_size=0.003, hash_type="fnv", mode="deterministic", return_grid_coord=True,
             return_inverse=True, sum_keys=["energy"]),
        dict(type="LogTransform", min_val=20.0, max_val=2000.0, log=True, keys=["energy"]),
        dict(type="BinaryLabel", key="segment_motif", values=[4], out_key="segment_noise"),
        dict(type="BinaryLabel", key="origin_segment_motif", values=[4], out_key="origin_segment_noise"),
        *(dict(type="JointLabel", keys=[key], combinations=[[c] for c in range(5)], out_key=key, ignore_index=-1)
          for key in ("segment_pid", "origin_segment_pid")),
        dict(type="ToTensor"),
        dict(type="Collect", keys=["coord", "grid_coord", "segment_pid", "instance_particle", "segment_noise",
                                   "origin_instance_particle", "origin_segment_pid", "origin_segment_noise",
                                   "inverse"], feat_keys=["coord", "energy"]),
    ],
    "sphenix-semseg": [
        dict(type="NormalizeCoord", center=[0.0, 0.0, 0.0], scale=180.0),
        dict(type="Copy", keys_dict={"segment_pid": "origin_segment_pid", "segment_motif": "origin_segment_motif"}),
        dict(type="GridSample", grid_size=0.003, hash_type="fnv", mode="deterministic", return_grid_coord=True,
             sum_keys=["energy"], return_inverse=True),
        dict(type="LogTransform", min_val=20.0, max_val=2000.0, log=True, keys=["energy"]),
        dict(type="BinaryLabel", key="segment_motif", values=[4], out_key="segment_noise"),
        dict(type="BinaryLabel", key="origin_segment_motif", values=[4], out_key="origin_segment_noise"),
        *(dict(type="JointLabel", keys=[key], combinations=[[c] for c in range(5)], out_key=key, ignore_index=-1)
          for key in ("segment_pid", "origin_segment_pid")),
        dict(type="ToTensor"),
        dict(type="Collect", keys=["coord", "grid_coord", "segment_pid", "segment_noise", "origin_segment_pid",
                                   "origin_segment_noise", "inverse"], feat_keys=["coord", "energy"],
             offset_keys_dict=dict(offset="coord", origin_offset="inverse")),
    ],
    "wc": [
        dict(type="LogTransform", min_val=0.01, max_val=1000.0, clip=True, keys=["energy"]),
        dict(type="FourierTime", periods_ns=[8.0 * 4**i for i in range(11)], keys=["time"], subtract_min=False),
        dict(type="ToTensor"),
        dict(type="Collect", keys=["coord", "grid_coord", "name", "inst_pe", "ring_pid", "ring_anc_pdg",
                                   "ring_anc_id", "ring_valid", "ring_momentum", "ring_direction", "ring_vertex",
                                   "ring_vertex_valid"], feat_keys=["coord", "energy", "time", "hit", "hidden"]),
    ],
    "next": [
        dict(type="NormalizeCoord", center=[0.0, 0.0, 1809.0], scale=3133.279910892099),
        dict(type="CenterShift", apply_z=True),
        dict(type="RescaleTotal", key="energy", total=2.458),
        dict(type="GridSample", grid_size=0.0008617168196860086, hash_type="fnv", mode="deterministic",
             return_grid_coord=True, sum_keys=["energy"]),
        dict(type="LogTransform", min_val=2.48e-05, max_val=0.025, keys=["energy"]),
        dict(type="ToTensor"),
        dict(type="Collect", keys=["coord", "grid_coord", "event_label"], feat_keys=["coord", "energy"]),
    ],
}


def transform(detector):
    """The evaluation pipeline of one set of Panda V2 models: ``"lartpc"`` and ``"sphenix"`` for the instance
    detectors, ``"lartpc-semseg"`` and ``"sphenix-semseg"`` for semantic segmentation, ``"wc"`` and ``"next"``."""
    return Compose(copy.deepcopy(TRANSFORMS[detector]))


def download(repo, patterns, local_dir=None):
    """Files of the Hub dataset ``DeepLearnPhysics/<repo>`` matching ``patterns``, cached in ``local_dir``."""
    local_dir = local_dir or os.path.join(CACHE, repo)
    snapshot_download(f"DeepLearnPhysics/{repo}", repo_type="dataset", allow_patterns=patterns, local_dir=local_dir)
    return local_dir


class PILArNetDataset(PILArNetH5Dataset):
    """PILArNet-M liquid argon TPC events at revision ``v3_extra``, the one Panda V2 was trained on, with its
    selection: voxels below 0.13 MeV are dropped. ``split`` is ``"train"``, ``"val"`` or ``"test"``."""

    def __init__(self, split="test", data_root=None, transform=None, **kwargs):
        data_root = data_root or download_pilarnet(
            split=split, revision="v3_extra", local_dir=os.path.join(CACHE, "PILArNet-M", "v3_extra")
        )
        super().__init__(data_root=data_root, split=split, revision="v3_extra", energy_threshold=0.13,
                         min_points=0, remove_low_energy_scatters=False, **kwargs)
        self.transform = transform or (lambda event: event)


class WANDSKLikeDataset(WANDRingSitesDataset):
    """WAND events in a Super-Kamiokande-like water Cherenkov detector: hit PMTs, voxelized as in the paper (grid
    0.03 in coordinates divided by 18.1 m), with up to 32 rings of at least 3 hits. ``config`` is ``"config_01"``
    for the pretraining split or ``"multi_primary"`` for the fine-tuning validation and test sets."""

    def __init__(self, split="test", config="multi_primary", data_root=None, transform=None, **kwargs):
        folder = f"{config}_packed" if split == "train" else config  # only the training shards are repacked
        data_root = data_root or download("wand-sk-like", ["metadata/*", f"{split}/{folder}/*"])
        super().__init__(data_root=data_root, split=split, config=config, max_rings=32, min_ring_hits=3,
                         coord_scale=18.1, grid_size=0.03, **kwargs)
        self.transform = transform or (lambda event: event)


class TPCpp10MDataset(_TPCpp10M):
    """TPCpp-10M events of the sPHENIX TPC from the original release, with the paper's selection: events with at
    most 3,200 points in ``validation`` and ``test``. ``split`` is ``"train"``, ``"validation"``, ``"test"`` or
    ``"unlabeled"``; ``unlabeled`` needs pimm's one-time preprocessing
    (``python -m pimm.datasets.preprocessing.tpcpp10m <data_root>``)."""

    def __init__(self, split="test", data_root=None, transform=None, **kwargs):
        folder = "unlabeled" if split == "unlabeled" else f"labeled/{split}"
        data_root = data_root or download("tpcpp-10m", [f"{folder}/*"])
        selection = dict(min_points=0, max_points=3200 if split in ("validation", "test") else None)
        super().__init__(data_root=data_root, split=split, **{**selection, **kwargs})
        self.transform = transform or (lambda event: event)


NEXT_SOURCES = [dict(name="Bi", label=0, pattern="Bi_part_*"), dict(name="0nubb", label=1, pattern="0nubb_part_*")]
NEXT_POOL = 1_000_000  # the pretraining pool: the first events of the seed-0 permutation of the train split
NEXT_SPLITS = {
    "train": dict(split="train", subset=(0, 0, NEXT_POOL)),
    "val": dict(split="val"),
    "test": dict(split="train", subset=(0, NEXT_POOL, None)),  # the events no encoder was pretrained on
}


def download_next(local_dir=None):
    """The NEXT-AISS release (20 tar parts of HDF5 files), each part unpacked once into its original folder."""
    local_dir = local_dir or os.path.join(CACHE, "next-aiss")
    parts = [f"{source}_part_{i}" for source in ("0nubb", "Bi") for i in range(1, 11)]
    missing = [p for p in parts if not os.path.isdir(os.path.join(local_dir, p))]
    if missing:
        download("next-aiss", [f"{p}.tar" for p in missing], local_dir)
        for part in missing:
            archive = os.path.join(local_dir, f"{part}.tar")
            with tarfile.open(archive) as tar:
                tar.extractall(local_dir, filter="data")
            os.remove(archive)
    return local_dir


class NEXTAISSDataset(NEXTH5Dataset):
    """NEXT-AISS events of a high-pressure xenon TPC, ²¹⁴Bi background (``event_label`` 0) and 0νββ signal (1), with
    the paper's selection: at least 512 hits that pass the topology cut. ``split``: ``"train"`` is the 1M-event
    pretraining pool, ``"val"`` the 5,000-per-source holdout, ``"test"`` the remaining train-split events."""

    def __init__(self, split="test", data_root=None, transform=None, **kwargs):
        if split not in NEXT_SPLITS:
            raise ValueError(f"split must be one of {sorted(NEXT_SPLITS)}, got {split!r}")
        super().__init__(data_root=data_root or download_next(), configs=NEXT_SOURCES, holdout_events_per_config=5000,
                         min_points=512, event_filter=[dict(type="NEXTTopologyCut")], **NEXT_SPLITS[split], **kwargs)
        self.transform = transform or (lambda event: event)
