"""TPCpp-10M (sPHENIX TPC simulation; Zenodo record 16970029, CC BY 4.0) read from the original release.

The release's ``labeled/<split>/{spacepoints,track_ids,pid_labels,noise_tags}[_NNN].npz`` and
``unlabeled/spacepoints_NNN.npz`` hold flat per-point ``data`` arrays and a per-event ``size``. Each item is the dict
that ``pimm.datasets.PILArNetH5Dataset(revision="v2", energy_threshold=0.0, remove_low_energy_scatters=False)``
returns for the same event of the PILArNet-format copy the Panda V2 models were trained and scored on, with the same
keys, dtypes, values and point order:

    coord                 (N, 3) float32   spacepoints[:, 1:4]  (x, y, z)
    energy                (N, 1) float32   spacepoints[:, 0]    (E)
    momentum              (N, 1) float32   0 (not published)
    vertex                (N, 3) float32   0 (not published)
    segment_motif         (N, 1) int32     1 (track), 4 where noise_tags; 1 for unlabeled
    segment_pid           (N, 1) int32     pid_labels (0 other, 1 pion, 2 kaon, 3 proton, 4 electron); 5 for unlabeled
    instance_particle     (N, 1) int32     track_ids compacted to 0..K-1 in id order; 0 for unlabeled
    instance_interaction  (N, 1) int32     0, -1 where noise_tags
    segment_interaction   (N, 1) int32     1, 0 where noise_tags
    name, split, revision                  the converted copy's "<file>.h5_<event>", its split name, "v2"

Splits: original ``train`` (shards 000-006 in order, 70,000 events) = converted ``train/tpcpp10m_train.h5``;
``validation`` (13,000) = ``val/tpcpp10m_val.h5``; ``test`` (7,000) = ``test/tpcpp10m_test.h5``; ``unlabeled``
shard NNN (100,000 each) = ``tpcpp10m_unlabeled_NNN.h5`` of the unlabeled copy, whose split name is ``train``. Event
i of an original file is event i of its converted file. The conversion dropped no events and no points; it ordered
each labeled event's points by a stable sort on track id (one cluster per track), which leaves the release's order
unchanged except in train events 21164 and 58638, where two tracks' points interleave. Unlabeled events keep the
release's order. ``max_points`` keeps events with at most that many points, as PILArNetH5Dataset's does; the paper scores
``test`` and ``validation`` (its first 1,000 kept events) with ``max_points=3200``.

The ``data`` members are deflate-compressed, so they cannot be memory-mapped: a shard is inflated whole on first
use. A labeled split keeps every shard it has read (train: 1.2 GB); unlabeled keeps one shard (1.4 GB), so read it
in shard order.
"""

import glob
import os

import numpy as np
import torch

# original split: (folder under data_root, converted file, converted split)
SPLITS = {
    "train": ("labeled/train", "tpcpp10m_train", "train"),
    "validation": ("labeled/validation", "tpcpp10m_val", "val"),
    "test": ("labeled/test", "tpcpp10m_test", "test"),
    "unlabeled": ("unlabeled", "tpcpp10m_unlabeled_{}", "train"),
}
LABELS = ("track_ids", "pid_labels", "noise_tags")


class TPCpp10MDataset(torch.utils.data.Dataset):
    """TPCpp-10M events of ``split`` under ``data_root`` (the unzipped release), as described in the module
    docstring. ``transform`` is a callable applied to each item's dict, e.g. ``pimm.datasets.transform.Compose``."""

    def __init__(self, data_root, split, transform=None, max_points=None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {sorted(SPLITS)}, got {split!r}")
        folder, file, self.split = SPLITS[split]
        self.labeled = split != "unlabeled"
        self.shards = sorted(glob.glob(os.path.join(data_root, folder, "spacepoints*.npz")))
        if not self.shards:
            raise FileNotFoundError(f"no spacepoints*.npz in {os.path.join(data_root, folder)}")
        # labeled shards were concatenated into one converted file; each unlabeled shard has its own
        self.files = [file.format(os.path.basename(p)[len("spacepoints_") : -len(".npz")]) for p in self.shards]
        self.transform = transform

        sizes = []
        for path in self.shards:
            with np.load(path) as f:
                sizes.append(f["size"])
        self.offsets = [np.concatenate([[0], np.cumsum(s)]) for s in sizes]  # point offsets of each shard's events
        self.first = np.concatenate([[0], np.cumsum([len(s) for s in sizes])])  # first event of each shard
        size = np.concatenate(sizes)
        self.index = np.flatnonzero(size <= (np.inf if max_points is None else max_points))
        self._cache = {}

    def _shard(self, k):
        """Shard ``k``'s arrays: spacepoints, then track ids, pid labels and noise tags when labeled."""
        if k not in self._cache:
            if not self.labeled:
                self._cache.clear()
            path = self.shards[k]
            folder, base = os.path.split(path)
            arrays = []
            for key in ("spacepoints",) + (LABELS if self.labeled else ()):
                with np.load(os.path.join(folder, base.replace("spacepoints", key))) as f:
                    arrays.append(f["data"])
            n = self.offsets[k][-1]
            if arrays[0].shape != (n, 4) or any(len(a) != n for a in arrays[1:]):
                raise ValueError(f"{path}: arrays do not match its {n} points: {[a.shape for a in arrays]}")
            self._cache[k] = arrays
        return self._cache[k]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        event = int(self.index[idx])
        k = int(np.searchsorted(self.first, event, side="right")) - 1
        local = event - int(self.first[k])
        start, end = self.offsets[k][local : local + 2]
        points, *labels = (a[start:end] for a in self._shard(k))
        n = len(points)
        if self.labeled:
            order = np.argsort(labels[0], kind="stable")  # the converter grouped each track's points
            points = points[order]
            track, pid, noise = (a[order] for a in labels)
            signal = ~noise
            instance = np.unique(track, return_inverse=True)[1]
        else:
            pid, signal, instance = np.full(n, 5), np.ones(n, bool), np.zeros(n)
        data = dict(
            coord=points[:, 1:].astype(np.float32),
            energy=points[:, :1].astype(np.float32),
            momentum=np.zeros((n, 1), np.float32),
            vertex=np.zeros((n, 3), np.float32),
            segment_motif=np.where(signal, 1, 4).astype(np.int32)[:, None],
            segment_pid=pid.astype(np.int32)[:, None],
            instance_particle=instance.astype(np.int32)[:, None],
            instance_interaction=np.where(signal, 0, -1).astype(np.int32)[:, None],
            segment_interaction=signal.astype(np.int32)[:, None],
            name=f"{self.files[k]}.h5_{event if self.labeled else local}",
            split=self.split,
            revision="v2",
        )
        return data if self.transform is None else self.transform(data)
