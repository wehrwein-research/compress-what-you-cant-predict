import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tqdm import tqdm
from torchvision.utils import make_grid

from models.sphere import SphereAETrainer
from my_datasets.single_frame_dataset import count_samples
from training.checkpoints import save_checkpoint, try_resume
from training.logger import WandbLogger, DebugLogger, Logger
from training.common import (
    unpack,
    compute_total_gradnorm,
    setup_dataloader,
    setup_distributed,
    setup_run,
    get_amp_context,
)

make_grid_args = {'nrow': 2, 'normalize': True, 'value_range': (-1, 1)}
HIDEBAR = False


def run(program_args, config):
    dist_flag, world_size = setup_run(program_args, config)
    if dist_flag:
        mp.spawn(main, args=(program_args, config), nprocs=world_size, join=True)
    else:
        main(0, program_args, config)


def main(rank, program_args, config):
    global HIDEBAR
    import training.common as tc

    LOGGING_RATE = config['hp']['logging_rate']
    IMG_LOGGING_RATE = config['hp']['img_logging_rate']
    EPOCHS = config['hp']['epochs']
    img_hw = config['vitae_tokenizer']['img_chw'][1:]

    dist_flag = setup_distributed(rank, config)

    if not rank and not program_args.offline:
        logger = WandbLogger(project='timescale-diffusion', name=program_args.name, config=config, device=tc.device)
    elif not rank:
        logger = DebugLogger(project='timescale-diffusion', name=program_args.name, config=config, device=tc.device)
    else:
        logger = Logger(device=tc.device)
        HIDEBAR = True

    print(f'device = {tc.device}')
    _model = SphereAETrainer.from_config(config)
    resume = try_resume(program_args.name)
    if resume:
        _model.load_state_dict(resume['model'])

    _model = _model.to(tc.device)
    raw_model = _model
    _model = torch.compile(_model, **config['compile'])
    if dist_flag:
        model = torch.nn.parallel.DistributedDataParallel(_model, device_ids=[rank])
    else:
        model = _model
    param_count = sum(p.numel() for p in raw_model.parameters())
    print(f'params = {param_count}  sphere_dim = {raw_model.bottleneck.sphere_dim}')
    logger.log('config', {'parameter_count': param_count})

    muon_params = [p for p in raw_model.parameters() if p.ndim == 2 and p.requires_grad]
    adam_params = [p for p in raw_model.parameters() if p.ndim != 2 and p.requires_grad]

    muon_optim = torch.optim.Muon(muon_params, **config['muon'])
    adam_optim = torch.optim.AdamW(adam_params, **config['adam'])

    world_size = config['distributed']['gpus'] if config.get('distributed', {}).get('enable', False) else 1
    steps_per_epoch = count_samples(config['data']['dir']) // (config['data']['batch_size'] * world_size)
    cosine = {'T_max': config['hp']['cosine_epochs'] * steps_per_epoch, **config['cosine']}

    warmup_steps = config['scheduler']['total_iters']
    muon_warmup = torch.optim.lr_scheduler.LinearLR(muon_optim, **config['scheduler'])
    muon_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(muon_optim, **cosine)
    adam_warmup = torch.optim.lr_scheduler.LinearLR(adam_optim, **config['scheduler'])
    adam_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(adam_optim, **cosine)

    muon_scheduler = torch.optim.lr_scheduler.SequentialLR(
        muon_optim, [muon_warmup, muon_cosine], milestones=[warmup_steps]
    )
    adam_scheduler = torch.optim.lr_scheduler.SequentialLR(
        adam_optim, [adam_warmup, adam_cosine], milestones=[warmup_steps]
    )

    start_epoch = 0
    if resume:
        muon_optim.load_state_dict(resume['optimizers']['muon'])
        adam_optim.load_state_dict(resume['optimizers']['adam'])
        muon_scheduler.load_state_dict(resume['schedulers']['muon'])
        adam_scheduler.load_state_dict(resume['schedulers']['adam'])
        start_epoch = resume['epoch'] + 1

    trn_dataloader = setup_dataloader(config['data'], rank=rank, size=img_hw)
    fid_key = f'{config["data"].get("dir", "")}@{img_hw[0]}x{img_hw[1]}'
    logger.setup_fid(trn_dataloader, cache_key=fid_key)
    trn_dataset = enumerate(trn_dataloader)
    val_dataloader = setup_dataloader(config['val_data'], rank=rank, size=img_hw)
    val_dataset = enumerate(val_dataloader)

    ctx, scaler, amp_dtype = get_amp_context(config)
    if dist_flag:
        dist.barrier()

    for epoch in range(start_epoch, EPOCHS):
        train(
            model,
            raw_model,
            trn_dataset,
            muon_optim,
            adam_optim,
            muon_scheduler,
            adam_scheduler,
            logger,
            ctx,
            scaler,
            LOGGING_RATE,
            IMG_LOGGING_RATE,
        )

        fid = logger.compute_fid()
        if fid is not None:
            logger.train_log(fid=fid)

        trn_dataloader = setup_dataloader(config['data'], rank=rank, size=img_hw)
        trn_dataset = enumerate(trn_dataloader)
        test(raw_model, val_dataset, logger, ctx)
        val_dataloader = setup_dataloader(config['val_data'], rank=rank, size=img_hw)
        val_dataset = enumerate(val_dataloader)
        if logger.is_primary:
            save_checkpoint(
                program_args.name,
                program_args.config_file,
                model=raw_model,
                epoch=epoch,
                optimizers={'muon': muon_optim, 'adam': adam_optim},
                schedulers={'muon': muon_scheduler, 'adam': adam_scheduler},
            )
        if dist_flag:
            dist.barrier()
    if dist_flag:
        dist.destroy_process_group()


def train(
    model,
    raw_model,
    dataset,
    muon_optim,
    adam_optim,
    muon_scheduler,
    adam_scheduler,
    logger,
    ctx,
    scaler,
    LOGGING_RATE,
    IMG_LOGGING_RATE,
):
    model.train()
    for step, batch in tqdm(dataset, disable=HIDEBAR):
        torch.compiler.cudagraph_mark_step_begin()
        muon_optim.zero_grad()
        adam_optim.zero_grad()
        x, _ = unpack(batch)
        with ctx:
            x_noisy, x_NOISY, losses = model(x)
        scaler.scale(losses['loss']).backward()

        scaler.unscale_(muon_optim)
        scaler.unscale_(adam_optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(muon_optim)
        scaler.step(adam_optim)
        scaler.update()
        muon_scheduler.step()
        adam_scheduler.step()

        logger.update_image_quality(x, x_noisy)

        gradnorm = compute_total_gradnorm([*model.parameters()])
        logger.train_log(
            **losses,
            gradnorm=gradnorm.sum(),
            muon_lr=muon_scheduler.get_last_lr()[0],
            adam_lr=adam_scheduler.get_last_lr()[0],
        )
        logger.iter()
        if step % LOGGING_RATE == 0 and step > 0:
            logger.update_fid(x_noisy)
            logger.train_log(**logger.compute_image_quality())
            logger.train_step()

        if step % IMG_LOGGING_RATE == 0 and logger.is_primary:
            count = min(8, x.shape[0])
            x_recon = raw_model.reconstruct(x[:count])
            samples = raw_model.generate(count, x.device)
            cropped = [x[:count], x_recon, x_noisy[:count], x_NOISY[:count]]
            grid = make_grid(torch.cat(cropped, dim=-1), **make_grid_args)
            logger.log_image('train', grid, 'real, recon, x_noisy, x_NOISY')
            logger.log_image('train_samples', make_grid(samples, **make_grid_args), 'random sphere samples')
        del batch


def test(model, dataset, logger, ctx, STEPS=25):
    model.eval()
    with torch.no_grad():
        for step, batch in tqdm(dataset, total=STEPS, disable=HIDEBAR):
            if step >= STEPS:
                break
            torch.compiler.cudagraph_mark_step_begin()
            x, _ = unpack(batch)
            count = min(x.shape[0], 8)
            with ctx:
                x_recon = model.reconstruct(x)
            logger.update_image_quality(x, x_recon, 'val')

            if step == 0:
                with ctx:
                    samples = model.generate(count, x.device)
                cropped = [x[:count], x_recon[:count]]
                logger.log_image('val', make_grid(torch.cat(cropped, dim=-1), **make_grid_args), 'x, recon')
                logger.log_image('val_samples', make_grid(samples, **make_grid_args), 'random sphere samples')

    logger.val_log(**logger.compute_image_quality('val'))
    logger.val_step()
    model.train()
