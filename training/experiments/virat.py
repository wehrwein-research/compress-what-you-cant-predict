import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tqdm import tqdm
from torchvision.utils import make_grid

from models.trainers import PriorTrainer
from my_datasets.single_frame_dataset import count_samples
from my_datasets.virat_dataset import create_dataloader
from training.checkpoints import resolve_checkpoint, save_checkpoint, try_resume
from training.logger import WandbLogger, DebugLogger, Logger
from training.common import (
    unpack,
    compute_total_gradnorm,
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

    dist_flag = setup_distributed(rank, config)

    if not rank and not program_args.offline:
        logger = WandbLogger(project='timescale-diffusion', name=program_args.name, config=config, device=tc.device)
    elif not rank:
        logger = DebugLogger(project='timescale-diffusion', name=program_args.name, config=config, device=tc.device)
    else:
        logger = Logger(device=tc.device)
        HIDEBAR = True

    _model = PriorTrainer.from_config(config)
    resume = try_resume(program_args.name)
    if resume:
        _model.load_state_dict(resume['model'])
    elif 'artifact' in config['hp']:
        checkpoint, _ = resolve_checkpoint(config['hp']['artifact'])
        ckpt = torch.load(str(checkpoint), map_location='cpu')['model']
        own = _model.state_dict()
        matched = {k: v for k, v in ckpt.items() if k in own and own[k].shape == v.shape}
        own.update(matched)
        _model.load_state_dict(own, strict=False)
        if not rank:
            print(f'checkpoint loaded ({len(matched)}/{len(own)} tensors)')

    _model = _model.to(tc.device)
    raw_model = _model
    _model = torch.compile(_model, **config['compile'])
    if dist_flag:
        model = torch.nn.parallel.DistributedDataParallel(_model, device_ids=[rank])
    else:
        model = _model
    if not rank:
        print(f'params = {sum(p.numel() for p in raw_model.parameters())}')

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

    muon_sched = torch.optim.lr_scheduler.SequentialLR(
        muon_optim, [muon_warmup, muon_cosine], milestones=[warmup_steps]
    )
    adam_sched = torch.optim.lr_scheduler.SequentialLR(
        adam_optim, [adam_warmup, adam_cosine], milestones=[warmup_steps]
    )

    start_epoch = 0
    if resume:
        muon_optim.load_state_dict(resume['optimizers']['muon'])
        adam_optim.load_state_dict(resume['optimizers']['adam'])
        muon_sched.load_state_dict(resume['schedulers']['muon'])
        adam_sched.load_state_dict(resume['schedulers']['adam'])
        start_epoch = resume['epoch'] + 1

    trn_dl = create_dataloader(config['data']['dir'], config['data']['batch_size'], rank=rank)
    val_dl = create_dataloader(config['val_data']['dir'], config['val_data']['batch_size'], rank=rank)

    ctx, scaler, amp_dtype = get_amp_context(config)
    if dist_flag:
        dist.barrier()

    for epoch in range(start_epoch, EPOCHS):
        train(
            model,
            raw_model,
            enumerate(trn_dl),
            muon_optim,
            adam_optim,
            muon_sched,
            adam_sched,
            logger,
            ctx,
            scaler,
            LOGGING_RATE,
            IMG_LOGGING_RATE,
        )
        trn_dl = create_dataloader(config['data']['dir'], config['data']['batch_size'], rank=rank)

        test(raw_model, enumerate(val_dl), logger, ctx)
        val_dl = create_dataloader(config['val_data']['dir'], config['val_data']['batch_size'], rank=rank)
        if logger.is_primary:
            save_checkpoint(
                program_args.name,
                program_args.config_file,
                model=raw_model,
                epoch=epoch,
                optimizers={'muon': muon_optim, 'adam': adam_optim},
                schedulers={'muon': muon_sched, 'adam': adam_sched},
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
    muon_sched,
    adam_sched,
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
        x, times = unpack(batch)
        with ctx:
            x_1, x_0, losses = model(x, times)
        scaler.scale(losses['loss']).backward()

        scaler.unscale_(muon_optim)
        scaler.unscale_(adam_optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(muon_optim)
        scaler.step(adam_optim)
        scaler.update()
        muon_sched.step()
        adam_sched.step()

        logger.update_image_quality(x, x_1)
        logger.update_image_quality(x, x_0, 'prior')

        gradnorm = compute_total_gradnorm([*model.parameters()])
        logger.train_log(
            **losses,
            gradnorm=gradnorm.sum(),
            muon_lr=muon_sched.get_last_lr()[0],
            adam_lr=adam_sched.get_last_lr()[0],
        )
        logger.iter()

        if step % LOGGING_RATE == 0 and step > 0:
            metrics = logger.compute_image_quality()
            metrics.update(logger.compute_image_quality('prior'))
            logger.train_log(**metrics)
            logger.train_step()

        if step % IMG_LOGGING_RATE == 0 and logger.is_primary:
            count = min(8, x_1.shape[0])
            with torch.no_grad(), ctx:
                x_p = raw_model.prior_only(times[:count])
            grid = make_grid(
                torch.cat([x[:count], x_p, x_1[:count]], dim=-1),
                **make_grid_args,
            )
            logger.log_image('train', grid, 'real, prior_only, x_pred')
        del batch


def test(model, dataset, logger, ctx, STEPS=25):
    model.eval()
    with torch.no_grad():
        for step, batch in tqdm(dataset, total=STEPS, disable=HIDEBAR):
            if step >= STEPS:
                break
            x, time = unpack(batch)
            with ctx:
                x_1 = model.inference(time, N=1)
            logger.update_image_quality(x, x_1, 'val')

            if step == 0:
                count = min(8, x.shape[0])
                with ctx:
                    p = model.prior_only(time[:count])
                    x_10 = model.inference(time[:count], N=10)
                grid = make_grid(
                    torch.cat([x[:count], p, x_1[:count], x_10[:count]], dim=-1),
                    **make_grid_args,
                )
                logger.log_image('val', grid, 'x, prior, 1step, 10step')

    logger.val_log(**logger.compute_image_quality('val'))
    logger.val_step()
    model.train()
