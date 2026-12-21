import os
import random
from typing import Iterable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from my_datasets.single_frame_dataset import create_dataloader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_float32_matmul_precision('medium')
torch.manual_seed(42)
torch._functorch.config.donated_buffer = False  # pyright: ignore


def unpack(batch) -> tuple[torch.Tensor, torch.Tensor]:
    x, tx = batch
    x = x.to(device, dtype=torch.float32, non_blocking=True)
    x = x / 127.5 - 1.0
    return x, tx.to(device, non_blocking=True)


def compute_total_gradnorm(parameters: Iterable) -> torch.Tensor:
    grads = [p.grad.detach().flatten() for p in parameters if p.grad is not None]
    return torch.cat(grads).norm()


def setup_dataloader(config: dict, rank: int = 0, size=None) -> DataLoader:
    return create_dataloader(**config, rank=rank, size=size)


THIRTY_MIN = 1800
ONE_DAY = 86_400
ONE_YEAR = 31_536_000


def add_timestamp_noise(times: torch.Tensor) -> torch.Tensor:
    b = times.shape[0]
    choice = torch.randint(0, 3, (b,), device=times.device)
    magnitude = torch.where(
        choice == 0,
        THIRTY_MIN,
        torch.where(choice == 1, ONE_DAY, ONE_YEAR),
    )
    sign = torch.randint(0, 2, (b,), device=times.device) * 2 - 1
    sign = torch.where(choice == 2, torch.ones_like(sign), sign)
    return (times + sign * magnitude).clamp(min=0)


def setup_distributed(rank, config):
    dist_flag = config.get('distributed', {}).get('enable', False)
    if dist_flag and dist.is_available():
        global device
        device = torch.device('cuda', rank)
        torch.cuda.set_device(rank)
        torch.set_num_threads(2)
        world_size = config['distributed']['gpus']
        dist.init_process_group(backend='nccl', world_size=world_size, rank=rank)
    return dist_flag


def setup_run(program_args, config):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = f'{random.SystemRandom().randint(28000, 30000)}'
    mp.set_start_method('spawn', force=True)
    dist_flag = config.get('distributed', {}).get('enable', False)
    if dist_flag and dist.is_available():
        world_size = config['distributed']['gpus']
        return True, world_size
    return False, 1


def get_amp_context(config):
    dt = config['hp'].get('dtype', 'check')
    if dt in ('check'):
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    elif dt in ('fp16', 'f16'):
        amp_dtype = torch.float16
    elif dt in ('fp32', 'f32'):
        amp_dtype = torch.float32
    else:
        amp_dtype = torch.bfloat16
    ctx = torch.autocast(device_type='cuda', dtype=amp_dtype)
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    return ctx, scaler, amp_dtype
