"""
ImagenTime (Naiman et al., NeurIPS 2024) on the benchmark datasets (etth1, etth2, stocks, eeg, exchange_rate, mujoco,
energy), for any window length.

  python run_unconditional.py --dataset etth1 --seq_len 64 --seed 1 --name imagentime_etth1_T64_s1

trains ImagenTime, generates --num_samples windows and writes outputs/<name>/{real_samples.npy, generated_samples.npy,
config.yaml} for evaluation/evaluate.py and evaluation/memorization.py.

The model (models/) and the training loop are the official ones. The official repository has configs only for its own
datasets and lengths, so image_config() derives the configuration from T with the rules those configs follow:
- T <= 256: delay embedding with delay 3 (all the authors' short configs) and the smallest embedding m, a multiple of 8,
  for which the image fits in m x m. This gives their configs at T = 24 (embedding 8, 8 x 8) and T = 96 (ETTh1: 32, 32 x 32).
- T > 256: STFT with n_fft = 2r - 1 and a hop giving r frames, r the multiple of 8 closest to 32 sqrt(T / 750). This gives
  all their long configs: FRED-MD (T = 728: 63, 23), NN5 (791: 63, 25), Temp-Rain (725: 63, 23), KDD-Cup (10920: 223, 98).
- attention at resolutions r, r/2, r/4 and batch size 128 for r <= 16, 32 above, as in those configs; U-Net width and
  channel multipliers from the authors' config of the same dataset for delay embedding (Stocks' for the datasets they did
  not use, which is also their ETTh1 config), and from their long configs for the STFT. 1000 epochs, lr 1e-4,
  weight decay 1e-5, 18 sampling steps, EMA, as in all their configs. Any value can be overridden on the command line.
Other changes from the official run_unconditional.py:
- data: the benchmark files in data/ (utils_data.benchmark_data_loading), min-max scaled as in ImagenTime, not reversed;
- the official script evaluates every 100 epochs on the training windows with its discriminative score and keeps the
  best checkpoint; here the final EMA weights are used, as for every other model of the benchmark, which avoids
  selecting on the evaluation metric. No loggers, DataLoader without worker processes (same batches);
- the STFT normalisation (per-bin min and max over the training windows, model.init_stft_embedder) is accumulated over
  chunks of windows, which gives the same values without holding the whole spectrogram in memory.
In models/img_transformations.py, img_to_ts returns its result on the model's device instead of calling .cuda().
"""
import argparse
import logging
import math
import os
import sys

import numpy as np
import torch
import torch.utils.data as Data

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model import ImagenTime
from models.sampler import DiffusionProcess
from utils.utils_data import benchmark_data_loading

HERE = os.path.dirname(os.path.abspath(__file__))
UNET = {"stocks": (128, [1, 2, 2, 2]), "energy": (128, [1, 2, 2, 4]), "mujoco": (64, [1, 2, 2, 2])}  # delay-embedding configs


def delay_cols(T, delay, embedding):
    """number of image columns built by DelayEmbedder.ts_to_img"""
    i = 0
    while i * delay + embedding <= T:
        i += 1
    if i * delay != T and i * delay + embedding > T:
        i += 1
    return i


def image_config(dataset, T, channels):
    if T <= 256:
        m = 8
        while delay_cols(T, 3, m) > m:
            m += 8
        r, unet_channels, ch_mult = m, *UNET.get(dataset, UNET["stocks"])
        cfg = dict(use_stft=False, delay=3, embedding=m, input_channels=channels)
    else:
        r0 = 32 * math.sqrt(T / 750)
        r, hop = next((r, hop) for r in sorted(range(8, 257, 8), key=lambda r: (abs(r - r0), r))
                      for hop in range(1, 2 * r) if 1 + T // hop == r)
        unet_channels, ch_mult = 128, [1, 2, 4, 4]
        cfg = dict(use_stft=True, n_fft=2 * r - 1, hop_length=hop, input_channels=2 * channels)
    return dict(cfg, img_resolution=r, attn_resolution=[r, r // 2, r // 4], unet_channels=unet_channels,
                ch_mult=ch_mult, batch_size=128 if r <= 16 else 32)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['etth1', 'etth2', 'stocks', 'eeg', 'exchange_rate', 'mujoco', 'energy'])
    parser.add_argument('--seq_len', type=int, default=24)
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--name', default=None, help='output folder outputs/<name> (default imagentime_<dataset>_T<seq_len>_s<seed>)')
    parser.add_argument('--num_samples', type=int, default=10000)
    parser.add_argument('--sample_batch_size', type=int, default=None, help='default 1000 for images up to 16 x 16, else 200')
    # --- diffusion process (official defaults) ---
    parser.add_argument('--beta1', type=float, default=1e-5, help='value of beta 1')
    parser.add_argument('--betaT', type=float, default=1e-2, help='value of beta T')
    parser.add_argument('--deterministic', action='store_true', default=False, help='deterministic sampling')
    # --- training, model and transform: defaults from image_config() and the authors' configs ---
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--delay', type=int)
    parser.add_argument('--embedding', type=int)
    parser.add_argument('--n_fft', type=int)
    parser.add_argument('--hop_length', type=int)
    parser.add_argument('--img_resolution', type=int)
    parser.add_argument('--unet_channels', type=int)
    parser.add_argument('--ch_mult', type=int, nargs='+')
    parser.add_argument('--attn_resolution', type=int, nargs='+')
    parser.add_argument('--diffusion_steps', type=int, default=18)
    parser.add_argument('--ema', type=bool, default=True)
    parser.add_argument('--ema_warmup', type=int, default=100)
    return parser.parse_args()


def main(args):
    args.name = args.name or f"imagentime_{args.dataset}_T{args.seq_len}_s{args.seed}"
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    ori_data = benchmark_data_loading(args.dataset, args.seq_len)
    for k, v in image_config(args.dataset, args.seq_len, ori_data.shape[2]).items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    args.sample_batch_size = args.sample_batch_size or (1000 if args.img_resolution <= 16 else 200)
    logging.info(args)
    logging.info(f"{args.dataset}: {ori_data.shape[0]} windows of length {ori_data.shape[1]} with {ori_data.shape[2]} channels")

    train_set = Data.TensorDataset(torch.from_numpy(ori_data))
    train_loader = Data.DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = ImagenTime(args=args, device=args.device).to(args.device)
    if args.use_stft:  # model.init_stft_embedder(train_loader), accumulated over chunks
        emb, lo, hi = model.ts_img, None, None
        for i in range(0, len(ori_data), 1000):
            real, imag = emb.stft_transform(torch.from_numpy(ori_data[i:i + 1000]))
            parts = torch.stack([real, imag])
            lo = parts.amin(1) if lo is None else torch.minimum(lo, parts.amin(1))
            hi = parts.amax(1) if hi is None else torch.maximum(hi, parts.amax(1))
        emb.min_real, emb.min_imag = lo
        emb.max_real, emb.max_imag = hi

    # optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    logging.info("number of model parameters: {}".format(sum(param.numel() for param in model.parameters())))

    # --- train model ---
    for epoch in range(args.epochs):
        model.train()
        model.epoch = epoch
        losses = []

        # --- train loop ---
        for i, data in enumerate(train_loader, 1):
            x_ts = data[0].to(args.device)
            x_img = model.ts_to_img(x_ts)
            optimizer.zero_grad()
            loss = model.loss_fn(x_img)
            if len(loss) == 2:
                loss, to_log = loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            model.on_train_batch_end()
            losses.append(loss.item())
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            logging.info(f"epoch {epoch}: loss {np.mean(losses):.4f}")

    logging.info("Training is complete")

    # --- generate with the EMA weights, as in the official evaluation loop ---
    gen_sig = []
    model.eval()
    with torch.no_grad():
        with model.ema_scope():
            process = DiffusionProcess(args, model.net, (args.input_channels, args.img_resolution, args.img_resolution))
            for i in range(0, args.num_samples, args.sample_batch_size):
                x_img_sampled = process.sampling(sampling_number=min(args.sample_batch_size, args.num_samples - i))
                gen_sig.append(model.img_to_ts(x_img_sampled).detach().cpu().numpy())
    gen_sig = np.vstack(gen_sig)

    # z-score both with the real windows' per-channel statistics (the four metrics are unaffected: evaluate.py min-max
    # scales both with the real data's range), so memorization distances are on the same scale as for the other models
    m = ori_data.mean((0, 1))
    s = np.array([ori_data[..., c].std() for c in range(ori_data.shape[2])])
    s[s == 0] = 1
    ori_data -= m
    ori_data /= s
    gen_sig = ((gen_sig - m) / s).astype(np.float32)
    out = os.path.join(HERE, "outputs", args.name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "real_samples.npy"), ori_data)
    np.save(os.path.join(out, "generated_samples.npy"), gen_sig)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        f.write(f"seed: {args.seed}\n")
    print(f"saved {gen_sig.shape} generated and {ori_data.shape} real windows to {out}")


if __name__ == '__main__':
    args = parse_args()
    torch.random.manual_seed(args.seed)
    np.random.seed(args.seed)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    main(args)
