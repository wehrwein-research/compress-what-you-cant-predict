from typing import Any
import time
import torch
import torch.distributed as dist
import torchmetrics.image as tmi
from tqdm import tqdm


class MetricTracker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('metric', torch.zeros(1))
        self.iters = 0

    @torch.no_grad
    def reset(self):
        torch.zero_(self.metric)  # pyright: ignore
        self.iters = 0

    @torch.no_grad
    def average(self) -> float:
        if self.iters == 0:
            return 0.0
        avg = float((self.metric).detach()) / self.iters  # pyright: ignore
        self.reset()
        return avg

    @torch.no_grad
    def update(self, new: torch.Tensor):
        self.metric.add_(new)  # pyright: ignore
        self.iters += 1


class Logger:
    """Silent no-op logger for off-rank processes."""

    is_primary = False

    def __init__(self, project=None, name=None, config=None, device: str | torch.device = 'cpu'):
        self.device = device
        self._quality = {}

    def iter(self):
        pass

    def log(self, prefix, data):
        pass

    def train_log(self, **kwargs):
        pass

    def train_step(self):
        pass

    def val_log(self, **kwargs):
        pass

    def val_step(self):
        pass

    def log_image(self, prefix, images, caption):
        pass

    def setup_fid(self, dataloader, cache_key=None):
        import hashlib
        from pathlib import Path
        from torchmetrics.image.fid import FrechetInceptionDistance

        self.fid = FrechetInceptionDistance(
            feature=2048, normalize=True, reset_real_features=False, sync_on_compute=False
        ).to(self.device)

        cache_path = None
        if cache_key:
            h = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
            cache_path = Path('.fid_cache') / f'{h}.pt'
            if cache_path.exists():
                cached = torch.load(cache_path, map_location=self.device, weights_only=True)
                self.fid.real_features_sum.copy_(cached['sum'])
                self.fid.real_features_cov_sum.copy_(cached['cov_sum'])
                self.fid.real_features_num_samples.copy_(cached['num_samples'])
                n = int(cached['num_samples'].item())
                if self.is_primary:
                    print(f'[FID] Loaded cached real statistics ({n} samples) from {cache_path}')
                return

        samples_seen = 0
        for batch in tqdm(dataloader, desc='Preloading FID real images', disable=not self.is_primary):
            images = batch[0].to(self.device, dtype=torch.float32)
            remaining = 20000 - samples_seen
            if remaining <= 0:
                break
            images = images[:remaining]
            if images.max() > 1.0:
                images = images / 255.0
            with torch.no_grad():
                self.fid.update(images, real=True)
            samples_seen += images.shape[0]
            if samples_seen >= 20000:
                break

        if cache_path and self.is_primary:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    'sum': self.fid.real_features_sum,
                    'cov_sum': self.fid.real_features_cov_sum,
                    'num_samples': self.fid.real_features_num_samples,
                },
                cache_path,
            )
            print(f'[FID] Saved real statistics ({samples_seen} samples) to {cache_path}')

    def update_fid(self, fake_images):
        if not hasattr(self, 'fid'):
            return
        with torch.no_grad():
            images = (fake_images.detach() + 1) / 2
            self.fid.update(images.clamp(0, 1), real=False)

    def compute_fid(self) -> float | None:
        if not hasattr(self, 'fid'):
            return None
        if dist.is_initialized():
            dist.all_reduce(self.fid.fake_features_sum)
            dist.all_reduce(self.fid.fake_features_cov_sum)
            dist.all_reduce(self.fid.fake_features_num_samples)
        try:
            score = float(self.fid.compute())
        except RuntimeError:
            return None
        self.fid.reset()
        return score

    def _quality_group(self, group):
        if group not in self._quality:
            self._quality[group] = {
                'psnr': tmi.PeakSignalNoiseRatio(data_range=(-1, 1), sync_on_compute=False).to(self.device),
                'ssim': tmi.StructuralSimilarityIndexMeasure(data_range=(-1, 1), sync_on_compute=False).to(self.device),
                'msssim': tmi.MultiScaleStructuralSimilarityIndexMeasure(data_range=(-1, 1), sync_on_compute=False).to(
                    self.device
                ),
            }
        return self._quality[group]

    def update_image_quality(self, x, y, group='decoder'):
        for m in self._quality_group(group).values():
            m.update(x, y)

    def compute_image_quality(self, group='decoder') -> dict:
        prefix = 'prior_' if group == 'prior' else ''
        result = {}
        for name, m in self._quality_group(group).items():
            val = m.compute()
            if dist.is_initialized():
                dist.all_reduce(val)
                val /= dist.get_world_size()
            result[f'{prefix}{name}'] = val
            m.reset()
        return result


class DebugLogger(Logger):
    """Console-only logger for offline runs."""

    is_primary = True

    def __init__(self, project, name, config=None, device: str | torch.device = 'cpu'):
        super().__init__(device=device)
        world_size = config['distributed']['gpus'] if config and config.get('distributed', {}).get('enable') else 1
        self.bsz = (config['data']['batch_size'] if config else 1) * world_size
        self.train_state = {}
        self.val_state = {}
        self.iters = 0
        self.global_step = 0
        self.t_start = time.monotonic()

    def iter(self):
        self.iters += 1

    def log(self, prefix: str, data: dict[str, Any]):
        print(f'[{prefix}]')
        for key, value in data.items():
            print(f'  {key}: {value:.6f}' if isinstance(value, float) else f'  {key}: {value}')

    def train_log(self, **kwargs):
        for k, v in kwargs.items():
            if k not in self.train_state:
                self.train_state[k] = MetricTracker().to(self.device)
            self.train_state[k].update(v)

    def train_step(self):
        self.global_step += self.bsz * self.iters
        t_end = time.monotonic()
        throughput = (self.bsz * self.iters) / (t_end - self.t_start)
        to_log = {k: v.average() for k, v in self.train_state.items() if v.iters > 0}
        to_log['training_samples'] = self.global_step
        to_log['throughput'] = throughput
        self.log('train', to_log)
        self.iters = 0
        self.t_start = t_end

    def val_log(self, **kwargs):
        for k, v in kwargs.items():
            if k not in self.val_state:
                self.val_state[k] = MetricTracker().to(self.device)
            self.val_state[k].update(v)

    def val_step(self):
        self.log('val', {k: v.average() for k, v in self.val_state.items() if v.iters > 0})

    def log_image(self, prefix, images, caption):
        shape = tuple(images.shape) if isinstance(images, torch.Tensor) else len(images)
        print(f'[{prefix}/images] {shape}, caption="{caption}"')


class WandbLogger(DebugLogger):
    is_primary = True

    def __init__(self, project, name, config, device):
        import wandb

        super().__init__(project, name, config, device)
        self.wandb = wandb
        self.project = project
        self.name = name
        wandb.init(project=project, name=name, config=config)
        self.wandb.define_metric('train/*', 'train/training_samples')
        self.wandb.define_metric('val/*', 'train/training_samples')

    def log(self, prefix: str, data: dict[str, Any]):
        self.wandb.log({f'{prefix}/{key}': data[key] for key in data.keys()})

    def train_step(self):
        self.global_step += self.bsz * self.iters
        t_end = time.monotonic()
        throughput = (self.bsz * self.iters) / (t_end - self.t_start)
        to_log = {f'train/{k}': v.average() for k, v in self.train_state.items() if v.iters > 0}
        to_log['train/training_samples'] = self.global_step
        to_log['train/throughput'] = throughput
        self.wandb.log(to_log)
        self.iters = 0
        self.t_start = t_end

    def val_step(self):
        self.wandb.log({f'val/{k}': v.average() for k, v in self.val_state.items() if v.iters > 0})

    def log_image(self, prefix, images, caption):
        if isinstance(images, torch.Tensor):
            self.wandb.log({f'{prefix}/images': self.wandb.Image(images, caption=caption)})
        else:
            self.wandb.log({f'{prefix}/images': [self.wandb.Image(img, caption=caption) for img in images]})
