"""Keep original CLIP inputs on the GPU and resample photo indices each epoch."""
import os
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from src.dataset import TeacherFeatureDataset, WorkerInvariantSampler


def loader_workers():
    # Colab may expose host CPUs in addition to its cgroup quota.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    cap = Path('/sys/fs/cgroup/cpu.max')
    if cap.exists():
        quota, period = cap.read_text().split()
        if quota != 'max':
            cpus = min(cpus, max(1, int(quota) // int(period)))
    return min(24, max(1, cpus - 1))


class ResidentPairs:
    def __init__(self, loader, workers, device='cuda'):
        ds = loader.dataset
        self.dataset = ds
        self.device = torch.device(device)
        self.batch = loader.batch_size
        self.steps = len(loader)
        self.orders = {}
        self.sketch_seed = ds.seed
        if not loader.drop_last or not isinstance(loader.sampler, WorkerInvariantSampler):
            raise ValueError('Expected the original epoch sampler with full batches')
        paths = ds.all_sketches_path + ds.all_photo_paths
        n = len(ds)
        size = ds.max_size
        start = time.monotonic()
        if self.device.type == 'cuda':
            need = len(paths) * 3 * size**2 * 2
            if torch.cuda.mem_get_info()[0] < need + 15 * 2**30:
                raise MemoryError('Insufficient free VRAM for the full gallery and validation')
        bank = torch.empty((len(paths), 3, size, size), device=device, dtype=torch.float16)
        source = DataLoader(TeacherFeatureDataset(paths, size), batch_size=64,
                            num_workers=workers, prefetch_factor=2 if workers else None,
                            pin_memory=self.device.type == 'cuda', shuffle=False,
                            generator=torch.Generator().manual_seed(ds.seed))
        pos = 0
        for x in source:
            bank[pos:pos+len(x)].copy_(x, non_blocking=True)
            pos += len(x)
        assert pos == len(paths)
        self.sk, self.ph = bank[:n], bank[n:]
        self.ts = ds.teacher_sketch_features.to(device)
        self.tp = ds.teacher_photo_features.to(device)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        print('Resident images', pos, 'workers', workers, 'seconds', round(time.monotonic()-start, 2), flush=True)

    def sampling(self, sketch_seed, photo_seed):
        if (self.sketch_seed, self.dataset.seed) != (sketch_seed, photo_seed):
            self.orders.clear()
        self.sketch_seed = sketch_seed
        self.dataset.seed = photo_seed

    def epoch(self, epoch):
        if epoch not in self.orders:
            ds = self.dataset
            sampler = WorkerInvariantSampler(ds, self.sketch_seed)
            sampler.epoch = epoch
            order = [(i, *ds.pair_indices(e, i)) for e, i in sampler]
            order = order[:self.steps * self.batch]
            self.orders[epoch] = torch.tensor(order, device=self.device).T.contiguous().view(3, self.steps, self.batch)
        for sk, ph, label in zip(*self.orders[epoch]):
            yield (self.ph.index_select(0, ph), self.sk.index_select(0, sk),
                   self.tp.index_select(0, ph), self.ts.index_select(0, sk), label)
