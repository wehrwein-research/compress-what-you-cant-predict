import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tqdm import tqdm
from torchvision.utils import make_grid

from models.trainers import PriorTrainer
from my_datasets.single_frame_dataset import count_samples
from training.checkpoints import resolve_checkpoint, save_checkpoint, try_resume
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
    world_size = config['distributed']['gpus'] if config.get('distributed', {}).get('enable', False) else 1
    STEPS = count_samples(config['data']['dir']) // (config['data']['batch_size'] * world_size)

    dist_flag = setup_distributed(rank, config)

    if not rank and not program_args.offline:
        logger = WandbLogger(project='timescale-diffusion', name=program_args.name, config=config, device=tc.device)
    elif not rank:
        logger = DebugLogger(project='timescale-diffusion', name=program_args.name, config=config, device=tc.device)
    else:
        logger = Logger(device=tc.device)
        HIDEBAR = True

    if not rank:
        print(f'device = {tc.device}')
        print(f'{STEPS = }')

    _model = PriorTrainer.from_config(config)
    resume = try_resume(program_args.name)
    if resume:
        _model.load_state_dict(resume['model'])
    elif 'artifact' in config['hp']:
        checkpoint, _ = resolve_checkpoint(config['hp']['artifact'])
        checkpoint = torch.load(str(checkpoint), map_location='cpu')['model']
        new_state_dict = _model.state_dict()
        pretrained_dict = {
            k: v for k, v in checkpoint.items() if k in new_state_dict and new_state_dict[k].shape == v.shape
        }
        new_state_dict.update(pretrained_dict)
        _model.load_state_dict(new_state_dict, strict=False)
        if not rank:
            print(
                f'checkpoint loaded ({len(pretrained_dict)}/{len(new_state_dict)} tensors, latent_sampler randomly initialized)'
            )

    _model = _model.to(tc.device)
    raw_model = _model
    _model = torch.compile(_model, **config['compile'])
    if dist_flag:
        model = torch.nn.parallel.DistributedDataParallel(_model, device_ids=[rank])
    else:
        model = _model
    param_count = sum(p.numel() for p in raw_model.parameters())
    if not rank:
        print(f'params = {param_count}')
    logger.log('config', {'parameter_count': param_count})

    muon_params = [p for p in raw_model.parameters() if p.ndim == 2 and p.requires_grad]
    adam_params = [p for p in raw_model.parameters() if p.ndim != 2 and p.requires_grad]

    muon_optim = torch.optim.Muon(muon_params, **config['muon'])
    adam_optim = torch.optim.AdamW(adam_params, **config['adam'])

    cosine = {'T_max': config['hp']['cosine_epochs'] * STEPS, **config['cosine']}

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

    trn_dataloader = setup_dataloader(config['data'], rank=rank)
    fid_key = config['data'].get('dir', '')
    logger.setup_fid(trn_dataloader, cache_key=fid_key)
    trn_dataset = enumerate(trn_dataloader)
    val_dataloader = setup_dataloader(config['val_data'], rank=rank)
    val_dataset = enumerate(val_dataloader)

    ctx, scaler, amp_dtype = get_amp_context(config)
    if not rank:
        print(f'{amp_dtype = }')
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
            STEPS,
        )

        fid = logger.compute_fid()
        if fid is not None:
            logger.train_log(fid=fid)

        trn_dataloader = setup_dataloader(config['data'], rank=rank)
        trn_dataset = enumerate(trn_dataloader)
        test(raw_model, val_dataset, logger, ctx)
        val_dataloader = setup_dataloader(config['val_data'], rank=rank)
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
    STEPS,
):
    model.train()
    for step, batch in tqdm(dataset, total=STEPS, disable=HIDEBAR):
        if step >= STEPS:
            break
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
        muon_scheduler.step()
        adam_scheduler.step()

        logger.update_image_quality(x, x_1)
        logger.update_image_quality(x, x_0, 'prior')

        gradnorm = compute_total_gradnorm([*model.parameters()])
        logger.train_log(
            **losses,
            gradnorm=gradnorm.sum(),
            muon_lr=muon_scheduler.get_last_lr()[0],
            adam_lr=adam_scheduler.get_last_lr()[0],
        )
        logger.iter()
        if step % LOGGING_RATE == 0 and step > 0:
            logger.update_fid(x_1)
            metrics = logger.compute_image_quality('prior')
            metrics.update(logger.compute_image_quality())
            logger.train_log(**metrics)
            logger.train_step()

        if step % IMG_LOGGING_RATE == 0 and logger.is_primary:
            count = min(8, x_1.shape[0])
            x_inf = raw_model.inference(times[:count])
            x_p = raw_model.prior_only(times[:count])
            cropped = [x[:count], x_p, x_1[:count], x_inf]
            images_to_log = torch.cat(cropped, dim=-1)
            grid = make_grid(images_to_log, **make_grid_args)
            logger.log_image('train', grid, 'real, prior_only, x_pred, cfg 1.0 @ 10 steps')
        del batch


def test(model, dataset, logger, ctx, STEPS=25):
    model.eval()
    with torch.no_grad():
        for step, batch in tqdm(dataset, total=STEPS, disable=HIDEBAR):
            if step >= STEPS:
                break
            torch.compiler.cudagraph_mark_step_begin()
            x, time = unpack(batch)
            count = min(x.shape[0], 8)
            with ctx:
                x_1 = model.inference(time, N=1)
            logger.update_image_quality(x, x_1, 'val')

            if step == 0:
                with ctx:
                    p = model.prior_only(time[:count])
                    x_10 = model.inference(time[:count], N=10)
                    x_25 = model.inference(time[:count], N=25)
                images_to_log = torch.cat([x[:count], p, x_1[:count], x_10[:count], x_25[:count]], dim=-1)
                logger.log_image(
                    'val', make_grid(images_to_log, **make_grid_args), 'x, prior_only, 1 step, 10 steps, 25 steps'
                )

    logger.val_log(**logger.compute_image_quality('val'))
    logger.val_step()
    model.train()
