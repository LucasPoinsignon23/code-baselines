"""
KoVAE (Naiman et al., ICLR 2024) on the benchmark datasets (etth1, etth2, stocks, eeg, exchange_rate, mujoco, energy),
for any window length.

  python run_regular.py --dataset etth1 --seq_len 64 --seed 1 --name kovae_etth1_T64_s1

trains KoVAE, generates --num_samples windows and writes outputs/<name>/{real_samples.npy, generated_samples.npy,
config.yaml} for evaluation/evaluate.py and evaluation/memorization.py.

The model (models/) and the training loop are the official ones. Changes from the official run_regular.py:
- data: the benchmark files in data/ (utils_data.benchmark_data_loading), min-max scaled as in KoVAE but not reversed;
- the loss weights default to the authors' Stocks script (stock_regular.sh) on Stocks and to the code defaults (the
  values of sine_regular.sh) elsewhere, since no other setting is released; any flag can still be given explicitly;
- no TensorFlow or Neptune (only used for seeding and logging), DataLoader without worker processes (same batches:
  the shuffling generator lives in the main process);
- after training, --num_samples windows are generated in chunks, after re-seeding as in the official script, instead
  of the official discriminative evaluation.
In models/kovae.py the prior creates its tensors on the model's device instead of calling .cuda().
"""
import argparse
import logging
import os
import pathlib
import random
import sys

import numpy as np
import torch
import torch.optim as optim
import torch.utils.data as Data

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.kovae import KoVAE
from utils.utils import agg_losses, log_losses, set_seed_device
from utils.utils_data import benchmark_data_loading

HERE = pathlib.Path(__file__).resolve().parent
WEIGHTS = {"stocks": dict(w_kl=.009, w_pred_prior=.03)}   # stock_regular.sh; the others keep the code defaults


def define_args():
    parser = argparse.ArgumentParser(description="KoVAE")

    # general
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--lr', type=float, default=7e-4)
    parser.add_argument('--weight_decay', type=float, default=0.)
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--pinv_solver', type=bool, default=False)
    parser.add_argument('--name', default=None, help='output folder outputs/<name> (default kovae_<dataset>_T<seq_len>_s<seed>)')
    parser.add_argument('--num_samples', type=int, default=10000)
    parser.add_argument('--sample_batch_size', type=int, default=1000)

    # data
    parser.add_argument("--dataset", required=True, choices=["etth1", "etth2", "stocks", "eeg", "exchange_rate", "mujoco", "energy"])
    parser.add_argument('--batch_size', type=int, default=64, metavar='N')
    parser.add_argument('--seq_len', type=int, default=24, metavar='N')
    parser.add_argument('--missing_value', type=float, default=0.)

    # model
    parser.add_argument('--batch_norm', type=bool, default=True)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--z_dim', type=int, default=16)
    parser.add_argument('--hidden_dim', type=int, default=20,
                        help='the hidden dimension of the output decoder lstm')

    # loss params
    parser.add_argument('--num_steps', type=int, default=1)
    parser.add_argument('--w_rec', type=float, default=1.)
    parser.add_argument('--w_kl', type=float, default=.007)
    parser.add_argument('--w_pred_prior', type=float, default=0.005)

    return parser


parser = define_args()
parser.set_defaults(**WEIGHTS.get(parser.parse_known_args()[0].dataset, {}))
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def main(args):

    args.device = set_seed_device(args.seed)
    args.name = args.name or f"kovae_{args.dataset}_T{args.seq_len}_s{args.seed}"

    # data parameters
    ori_data = benchmark_data_loading(args.dataset, args.seq_len)
    args.inp_dim = ori_data.shape[-1]
    train_set = Data.TensorDataset(torch.from_numpy(ori_data))

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = Data.DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True, num_workers=0,
                                   worker_init_fn=seed_worker, generator=g)

    logging.info(f"{args.dataset}: {ori_data.shape[0]} windows of length {ori_data.shape[1]} with {ori_data.shape[2]} channels")

    # create model
    model = KoVAE(args).to(device=args.device)

    # optimizer
    optimizer = optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)

    params_num = sum(param.numel() for param in model.parameters())

    logging.info(args)
    logging.info("number of model parameters: {}".format(params_num))

    logging.info("Starting training loop at step %d." % (0,))

    for epoch in range(0, args.epochs):
        model.train()
        losses_agg_tr = []
        for i, data in enumerate(train_loader, 1):
            X = data[0].to(args.device)

            optimizer.zero_grad()
            x_rec, Z_enc, Z_enc_prior = model(X)

            losses = model.loss(X, x_rec, Z_enc, Z_enc_prior)  # x_rec, x_pred_rec, z, z_pred_, Ct
            losses[0].backward()
            optimizer.step()

            losses_agg_tr = agg_losses(losses_agg_tr, losses)

        # log losses
        log_losses(epoch, losses_agg_tr, model.names)

    logging.info("Training is complete")

    # generate datasets:
    args.device = set_seed_device(args.seed)
    model.eval()
    with torch.no_grad():
        generated_data = []
        for i in range(0, args.num_samples, args.sample_batch_size):
            n_sample = min(args.sample_batch_size, args.num_samples - i)
            generated_data.append(model.sample_data(n_sample).detach().cpu().numpy())
    generated_data = np.vstack(generated_data)

    logging.info("Data generation is complete")

    # z-score both with the real windows' per-channel statistics (the four metrics are unaffected: evaluate.py min-max
    # scales both with the real data's range), so memorization distances are on the same scale as for the other models
    m = ori_data.mean((0, 1))
    s = np.array([ori_data[..., c].std() for c in range(ori_data.shape[2])])
    s[s == 0] = 1
    ori_data -= m
    ori_data /= s
    generated_data = ((generated_data - m) / s).astype(np.float32)
    out = HERE / "outputs" / args.name
    os.makedirs(out, exist_ok=True)
    np.save(out / "real_samples.npy", ori_data)
    np.save(out / "generated_samples.npy", generated_data)
    (out / "config.yaml").write_text(f"seed: {args.seed}\n")
    print(f"saved {generated_data.shape} generated and {ori_data.shape} real windows to {out}")


if __name__ == '__main__':
    main(args)
