"""Flow matching on wavelet coefficients with a channel-token transformer as velocity network."""

import torch
import torch.nn as nn
import pytorch_lightning as pl
import numpy as np
import contextlib

from .layers import TimeEmbedding
from .learnable_wavelet import LearnableWaveletTransform
from .channel_transformer import WaveletChannelTransformer
from .wavelet_losses import get_wavelet_loss_fn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, LambdaLR, OneCycleLR

LOG_LEVEL_LOSSES_EVERY = 100    # epochs between per-level loss prints


class WaveletFlowMatchingTransformer(pl.LightningModule):
    def __init__(self, data_module=None, config=None, **kwargs):
        if config is None:
            raise ValueError("WaveletFlowMatchingTransformer requires 'config' to be provided.")

        d_model        = int(config['model']['d_model'])
        depth          = int(config['model']['depth'])
        n_heads        = int(config['model']['n_heads'])
        time_embed_dim = int(config['model']['time_embed_dim'])
        dropout        = float(config['model']['dropout'])
        mlp_ratio      = float(config['model']['mlp_ratio'])
        channel_embedding = bool(config['model'].get('channel_embedding', True))
        loss_strategy  = str(config['loss']['strategy'])
        fm_num_steps   = config['sampling']['fm_num_steps']
        fm_alpha       = config['sampling']['fm_alpha']
        fm_t_sampling  = config['sampling']['fm_t_sampling']
        fm_t_loc       = config['sampling']['fm_t_loc']
        fm_t_scale     = config['sampling']['fm_t_scale']
        ema_cfg        = config['ema']
        max_epochs     = config['training']['epochs']
        scheduler_type = config['optimizer']['scheduler_type']
        warmup_epochs  = config['optimizer']['warmup_epochs']
        lr             = config['optimizer']['lr']
        onecycle_max_lr    = float(config['optimizer']['onecycle_max_lr'])
        onecycle_pct_start = float(config['optimizer']['onecycle_pct_start'])
        weight_decay       = float(config['optimizer']['weight_decay'])
        adam_betas         = tuple(float(b) for b in config['optimizer']['betas'])
        adam_eps           = float(config['optimizer']['eps'])
        cosine_eta_min   = kwargs.get('cosine_eta_min', 1e-6)
        plateau_patience = kwargs.get('plateau_patience', 50)
        plateau_factor   = kwargs.get('plateau_factor', 0.7)

        super().__init__()
        self.data_module = data_module
        self.d_model = d_model
        self.depth = depth
        self.n_heads = n_heads
        self.dropout = dropout
        self.mlp_ratio = mlp_ratio
        self.channel_embedding = channel_embedding
        self.time_embed_dim = time_embed_dim
        self.loss_strategy = loss_strategy
        self.max_epochs = max_epochs
        self.log_level_losses_every = LOG_LEVEL_LOSSES_EVERY

        self.fm_num_steps = fm_num_steps
        self.fm_alpha     = fm_alpha

        if fm_t_sampling not in ('uniform', 'logitnorm'):
            raise ValueError(f"sampling.fm_t_sampling must be 'uniform' or 'logitnorm', got {fm_t_sampling!r}")
        self.fm_t_sampling = fm_t_sampling
        self.fm_t_loc      = fm_t_loc
        self.fm_t_scale    = fm_t_scale

        self.ema_enabled      = bool(ema_cfg['enabled'])
        self.ema_decay        = float(ema_cfg['decay'])
        self.ema_update_every = int(ema_cfg['update_every'])
        self.ema_start_step   = int(ema_cfg['start_step'])
        self._ema_shadow      = None

        self.scheduler_type = scheduler_type
        self.warmup_epochs = warmup_epochs
        self.lr = lr
        self.cosine_eta_min = cosine_eta_min
        self.plateau_patience = plateau_patience
        self.plateau_factor = plateau_factor

        self.weight_decay = weight_decay
        self.adam_betas = adam_betas
        self.adam_eps = adam_eps
        self.onecycle_max_lr = onecycle_max_lr
        self.onecycle_pct_start = onecycle_pct_start

        self.steps_per_epoch = None
        self.total_training_steps = None

        if data_module is None:
            raise ValueError("Data module must be provided to initialize wavelet structure")
        wavelet_info = data_module.get_wavelet_info()
        self.dataset_name = data_module.dataset_name
        self.input_dim = data_module.get_input_dim()
        self.coeffs_shapes = wavelet_info['coeffs_shapes']
        self.levels = wavelet_info['levels']
        self.level_dims = wavelet_info['level_dims']
        self.level_start_indices = wavelet_info['level_start_indices']
        self.num_features = wavelet_info['n_features']
        self.wavelet_type = wavelet_info.get('wavelet_type', 'db2')
        self.wavelet_mode = str(wavelet_info.get('mode', 'symmetric'))
        self.standardize_levels = bool(wavelet_info.get('standardize_levels', False))

        # learnable=False: the data module gives precomputed coefficients.
        # learnable=True: it gives raw signals and the lattice DWT below runs inside the training step.
        wv_cfg = config['wavelet']
        self.wavelet_learnable = bool(wv_cfg['learnable'])
        self.wavelet_lr_mult   = float(wv_cfg['lr_mult'])
        if self.wavelet_learnable:
            seq_len_for_wavelet = int(wavelet_info['original_shape'][1])
            self.learnable_wavelet = LearnableWaveletTransform(
                seq_len=seq_len_for_wavelet,
                levels=self.levels,
                mode=self.wavelet_mode,
                wavelet=self.wavelet_type,
                trainable=True,
            )
            assert list(self.learnable_wavelet.coeff_level_dims) == list(self.level_dims), (
                f"learnable wavelet level dims {self.learnable_wavelet.coeff_level_dims} != "
                f"data-module level dims {self.level_dims}")
        else:
            self.learnable_wavelet = None

        self.wavelet_loss_fn = get_wavelet_loss_fn(
            level_dims=self.level_dims,
            level_start_indices=self.level_start_indices,
            strategy=self.loss_strategy,
        )

        self.time_embedding = TimeEmbedding(time_embed_dim)

        self.channel_transformer = WaveletChannelTransformer(
            level_dims=self.level_dims,
            level_start_indices=self.level_start_indices,
            num_features=self.num_features,
            d_model=d_model,
            depth=depth,
            n_heads=n_heads,
            time_embed_dim=time_embed_dim,
            dropout=dropout,
            mlp_ratio=mlp_ratio,
            channel_embedding=channel_embedding,
        )

        self.apply(self._init_weights)
        self.channel_transformer.zero_init_conditioning()

        self.print_model_info()

        self.training_losses = []
        self.epoch_losses = []

        # per-epoch history written to training_history.json
        self.config              = config
        self.experiment_dir      = None
        self.training_history    = []
        self._epoch_level_losses = []
        self._epoch_a_grad_norms = []
        self._last_level_mse     = None

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def print_model_info(self):
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if self.fm_alpha > 1:
            alpha_note = "steps concentrated near t=1, the data side"
        elif self.fm_alpha < 1:
            alpha_note = "steps concentrated near t=0, the noise side"
        else:
            alpha_note = "uniform grid"

        print(f"\n{'='*60}")
        print("WAVELET FLOW MATCHING TRANSFORMER MODEL INFO")
        print(f"{'='*60}")
        print(f"Dataset: {self.dataset_name}")
        print(f"Wavelet: {self.wavelet_type}, {self.levels} levels, mode={self.wavelet_mode}")
        if self.wavelet_learnable:
            lw = self.learnable_wavelet
            print(f"  Learnable wavelet: ON ({lw.num_stages - 1} free angle(s), "
                  f"sum(phi)=pi/4 fixed, {self.wavelet_type} init (filter length "
                  f"{lw.filt_len}); lr_mult={self.wavelet_lr_mult}, "
                  f"orthonormal={lw.orthonormal})")
        else:
            print(f"  Learnable wavelet: OFF (fixed {self.wavelet_type})")
        if self.standardize_levels:
            print("  Level standardization: ON (unit variance per level, "
                  "undone by the inverse transform)")
        else:
            print("  Level standardization: OFF")
        print(f"Coefficients per channel (input_dim): {self.input_dim}")
        print(f"Channels (tokens): {self.num_features}")
        print(f"Loss: {self.loss_strategy}" +
              (" (L = sum_l MSE_l, equal weight per level)" if self.loss_strategy == "level_mean"
               else " (L = MSE over all coefficients)"))
        print("Training: Flow Matching (velocity target v = x_0 - z_0, linear path)")
        print(f"  Train t-sampling: {self.fm_t_sampling}" +
              (f" (loc={self.fm_t_loc}, scale={self.fm_t_scale})"
               if self.fm_t_sampling == 'logitnorm' else ""))
        print("Sampling: deterministic Euler ODE")
        print(f"  Euler steps: {self.fm_num_steps}")
        print(f"  t-shift alpha: {self.fm_alpha} ({alpha_note})")
        if self.ema_enabled:
            print(f"  EMA: enabled (decay={self.ema_decay}, "
                  f"update_every={self.ema_update_every}, start_step={self.ema_start_step})")
        else:
            print("  EMA: disabled")
        print(f"Backbone: channel-token transformer — d_model={self.d_model}, "
              f"depth={self.depth}, heads={self.n_heads}, mlp_ratio={self.mlp_ratio}, "
              f"dropout={self.dropout}, time_embed_dim={self.time_embed_dim}")
        if self.channel_embedding:
            print(f"  Channel embedding: ON (learned channel-id added to each token, "
                  f"{self.num_features} x {self.d_model} params)")
        else:
            print("  Channel embedding: OFF (tokens carry coefficients only; "
                  "backbone is permutation-equivariant across channels)")
        print(f"Optimizer: AdamW (lr={self.lr}, betas={self.adam_betas}, "
              f"eps={self.adam_eps}, weight_decay={self.weight_decay}), "
              f"scheduler={self.scheduler_type}")
        print(f"Trainable parameters: {n_params/1e6:.2f}M")

        print("\nWavelet level details:")
        for i, dim in enumerate(self.level_dims):
            print(f"  Level {i}: {dim} coefficients")
        print(f"{'='*60}\n")

    def forward(self, x, t):
        # x: (B, total_coeffs, F), t: (B,) in [0, 1]
        time_embed = self.time_embedding(t)
        return self.channel_transformer(x, time_embed)

    def _to_coeffs(self, batch0):
        if self.wavelet_learnable:
            return self.learnable_wavelet.forward_dwt(batch0)
        return batch0

    def coeffs_to_timeseries(self, coeffs):
        # learned inverse if the wavelet is learnable, else pywt.waverec. Returns [B, seq_len, F]
        if self.wavelet_learnable:
            if not isinstance(coeffs, torch.Tensor):
                coeffs = torch.as_tensor(coeffs)
            coeffs = coeffs.to(self.learnable_wavelet.a.device).float()
            with torch.no_grad():
                ts = self.learnable_wavelet.inverse_dwt(coeffs)
            return ts.detach().cpu()
        return self.data_module.convert_wavelet_to_timeseries(coeffs)

    def compute_loss(self, x_0):
        # z_t = t x_0 + (1-t) z0, target v = x_0 - z0
        z0 = torch.randn_like(x_0)
        if self.fm_t_sampling == 'logitnorm':
            t = torch.sigmoid(self.fm_t_loc + self.fm_t_scale * torch.randn(x_0.shape[0], device=self.device))
        else:
            t = torch.rand(x_0.shape[0], device=self.device)

        t_bcst  = t.view(-1, 1, 1)
        z_t     = t_bcst * x_0 + (1.0 - t_bcst) * z0

        v_target = x_0 - z0
        v_pred   = self(z_t, t)

        loss = self.wavelet_loss_fn(v_target, v_pred)

        with torch.no_grad():
            se = (v_pred.detach() - v_target.detach()) ** 2
            level_mse = torch.stack([
                se[:, s:s + d, :].mean()
                for s, d in zip(self.level_start_indices, self.level_dims)
            ])
            self._last_level_mse = level_mse.tolist()
        return loss

    def training_step(self, batch, batch_idx):
        x_in = batch[0]

        if torch.isnan(x_in).any():
            print(f"WARNING: NaN detected in batch input at step {batch_idx}")
            x_in = torch.nan_to_num(x_in, nan=0.0, posinf=1.0, neginf=-1.0)

        x_0 = self._to_coeffs(x_in)

        loss = self.compute_loss(x_0)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"CRITICAL: NaN/Inf loss detected at step {batch_idx} — skipping this step")
            print(f"Input stats: mean={x_in.mean().item():.6f}, std={x_in.std().item():.6f}")
            return None

        self.log('train_loss', loss, on_step=False, on_epoch=True, logger=False, sync_dist=True)

        self.training_losses.append(loss.item())
        if self._last_level_mse is not None:
            self._epoch_level_losses.append(self._last_level_mse)
        return loss

    def on_train_batch_start(self, batch, batch_idx):
        if self.scheduler_type != "plateau_warmup" or self.global_step >= self._warmup_steps:
            return
        scale = (self.global_step + 1) / float(self._warmup_steps)
        for g, base_lr in zip(self.optimizers().param_groups, self._base_lrs):
            g['lr'] = base_lr * scale

    def on_after_backward(self):
        # gradient norm on the wavelet angle before clipping, logged per epoch
        if self.wavelet_learnable and self.learnable_wavelet.a.grad is not None:
            self._epoch_a_grad_norms.append(
                float(self.learnable_wavelet.a.grad.detach().norm()))

    @torch.no_grad()
    def _ema_init(self):
        self._ema_shadow = {
            name: p.detach().clone()
            for name, p in self.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def _ema_update(self):
        d = self.ema_decay
        for name, p in self.named_parameters():
            if not p.requires_grad or name not in self._ema_shadow:
                continue
            s = self._ema_shadow[name]
            if s.device != p.device:
                s = s.to(p.device)
                self._ema_shadow[name] = s
            s.mul_(d).add_(p.detach(), alpha=1.0 - d)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if not self.ema_enabled:
            return
        step = int(self.global_step)
        if step < self.ema_start_step:
            return
        if self._ema_shadow is None:
            self._ema_init()
        if (step % max(1, self.ema_update_every)) == 0:
            self._ema_update()

    @contextlib.contextmanager
    def ema_scope(self):
        if self._ema_shadow is None:
            yield
            return
        backup = {
            name: p.detach().clone()
            for name, p in self.named_parameters()
            if p.requires_grad and name in self._ema_shadow
        }
        try:
            for name, p in self.named_parameters():
                if name in self._ema_shadow:
                    p.data.copy_(self._ema_shadow[name].to(p.device))
            yield
        finally:
            for name, p in self.named_parameters():
                if name in backup:
                    p.data.copy_(backup[name])

    def on_save_checkpoint(self, checkpoint):
        if self.ema_enabled and self._ema_shadow is not None:
            checkpoint['ema_shadow'] = {
                name: t.detach().cpu() for name, t in self._ema_shadow.items()
            }

    def on_load_checkpoint(self, checkpoint):
        shadow = checkpoint.get('ema_shadow', None)
        if shadow is not None:
            self._ema_shadow = {name: t.clone() for name, t in shadow.items()}

    def on_train_epoch_end(self):
        n_batches = max(len(self.trainer.train_dataloader), 1)
        epoch_avg = float(np.mean(self.training_losses[-n_batches:]))
        self.epoch_losses.append(epoch_avg)

        level_losses = None
        if len(self._epoch_level_losses) > 0:
            level_arr = np.mean(np.asarray(self._epoch_level_losses, dtype=float), axis=0)
            level_losses = [
                {"level": i,
                 "loss":  float(level_arr[i])}
                for i in range(len(level_arr))
            ]
        a_grad_norm = (float(np.mean(self._epoch_a_grad_norms))
                       if self._epoch_a_grad_norms else None)
        self._epoch_level_losses = []
        self._epoch_a_grad_norms = []

        try:
            lr = self.optimizers().param_groups[0]['lr']
        except Exception:
            lr = None

        if self.trainer.is_global_zero:
            wavelet_angles = None
            if self.wavelet_learnable:
                deg = self.learnable_wavelet.current_angles_deg()
                rad = [float(t) for t in self.learnable_wavelet.angles().detach()]
                wavelet_angles = {
                    "a":         [float(v) for v in self.learnable_wavelet.a.detach()],
                    "phi_deg": deg,
                    "phi_rad": rad,
                    "phi_init_deg": [float(t) * 180.0 / np.pi
                                       for t in self.learnable_wavelet.phi_init],
                    "a_grad_norm": a_grad_norm,
                    "phi0_deg": deg[0],
                    "phi1_deg": deg[1] if len(deg) > 1 else deg[0],
                }
            self._save_training_record(self.current_epoch, epoch_avg, lr, level_losses,
                                       wavelet_angles=wavelet_angles)
            msg = f"Epoch {self.current_epoch} - Avg Loss: {epoch_avg:.6f}"
            if lr is not None:
                msg += f" - lr: {lr:.2e}"
            if self.wavelet_learnable:
                deg = self.learnable_wavelet.current_angles_deg()
                a_norm = float(self.learnable_wavelet.a.detach().norm())
                msg += (" - wavelet[phi=" +
                        ",".join(f"{t:.2f}" for t in deg) +
                        f" deg, |a|={a_norm:.4f}]")
            print(msg)

            if (self.log_level_losses_every > 0
                    and self.current_epoch % self.log_level_losses_every == 0
                    and level_losses is not None):
                print(f"Epoch {self.current_epoch} Level Losses:")
                for rec in level_losses:
                    print(f"  Level {rec['level']}: {rec['loss']:.6f}")

    def _save_training_record(self, epoch, epoch_avg, lr, level_losses, wavelet_angles=None):
        import json
        from pathlib import Path

        record = {
            "epoch":        int(epoch),
            "global_loss":  float(epoch_avg),
            "lr":           (float(lr) if lr is not None else None),
            "level_losses": level_losses,
        }
        if wavelet_angles is not None:
            record["wavelet_angles"] = wavelet_angles
        self.training_history.append(record)

        exp_dir = getattr(self, "experiment_dir", None)
        if exp_dir is None:
            return
        exp_dir = Path(exp_dir)
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "training_history.json").write_text(
            json.dumps(self.training_history, indent=2))

    def setup(self, stage=None):
        if self.trainer is not None and getattr(self.trainer, "estimated_stepping_batches", None):
            self.total_training_steps = int(self.trainer.estimated_stepping_batches)
            self.steps_per_epoch = max(1, self.total_training_steps // max(1, self.max_epochs))
            return

        try:
            if self.trainer is not None and getattr(self.trainer, "datamodule", None) is not None:
                train_dl = self.trainer.datamodule.train_dataloader()
                if train_dl is not None:
                    self.steps_per_epoch = len(train_dl)
        except Exception:
            self.steps_per_epoch = None

        if self.steps_per_epoch is not None and self.steps_per_epoch > 0:
            self.total_training_steps = int(self.max_epochs * self.steps_per_epoch)
        else:
            self.total_training_steps = None

    def configure_optimizers(self):
        # the wavelet angle gets its own param group with a smaller lr and no weight decay
        if self.wavelet_learnable:
            wavelet_params = list(self.learnable_wavelet.parameters())
            wavelet_ids = {id(p) for p in wavelet_params}
            main_params = [p for p in self.parameters() if id(p) not in wavelet_ids]
            wavelet_lr = self.lr * self.wavelet_lr_mult
            param_groups = [
                {"params": main_params,    "lr": self.lr},
                {"params": wavelet_params, "lr": wavelet_lr, "weight_decay": 0.0},
            ]
            optimizer = torch.optim.AdamW(
                param_groups, lr=self.lr, weight_decay=self.weight_decay,
                eps=self.adam_eps, betas=self.adam_betas
            )
        else:
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
                eps=self.adam_eps,
                betas=self.adam_betas
            )

        if self.total_training_steps is None:
            self.steps_per_epoch = 1
            self.total_training_steps = int(self.max_epochs)
        warmup_steps = int(self.warmup_epochs * max(self.steps_per_epoch, 1))

        if self.scheduler_type == "cosine_warmup":
            def _cosine_warmup_lambda(current_step: int):
                total_steps = max(int(self.total_training_steps or 0), 1)
                warmup = max(int(warmup_steps), 0)
                warmup = min(warmup, total_steps - 1)

                if warmup > 0 and current_step < warmup:
                    return (current_step + 1) / float(warmup)

                decay_steps = max(total_steps - warmup, 1)
                progress = (current_step - warmup) / float(decay_steps)
                progress = max(0.0, min(1.0, progress))

                min_scale = float(self.cosine_eta_min) / float(self.lr if self.lr != 0 else 1e-12)
                scale = min_scale + (1.0 - min_scale) * 0.5 * (1.0 + np.cos(np.pi * progress))
                return float(scale)

            scheduler = LambdaLR(optimizer, lr_lambda=_cosine_warmup_lambda)
            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

        elif self.scheduler_type == "plateau_warmup":
            self._warmup_steps = warmup_steps
            self._base_lrs = [g['lr'] for g in optimizer.param_groups]
            plateau_scheduler = ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=self.plateau_factor,
                patience=self.plateau_patience,
                threshold=1e-4
            )
            return [optimizer], [
                {"scheduler": plateau_scheduler, "monitor": "train_loss", "interval": "epoch"}
            ]

        elif self.scheduler_type == "onecycle":
            if self.wavelet_learnable:
                max_lr = [self.onecycle_max_lr, self.onecycle_max_lr * self.wavelet_lr_mult]
            else:
                max_lr = self.onecycle_max_lr
            scheduler = OneCycleLR(
                optimizer,
                max_lr=max_lr,
                total_steps=self.total_training_steps,
                pct_start=self.onecycle_pct_start,
                anneal_strategy='cos'
            )
            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

        elif self.scheduler_type == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=self.total_training_steps,
                eta_min=self.cosine_eta_min
            )
            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

        elif self.scheduler_type == "plateau":
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=self.plateau_factor,
                patience=self.plateau_patience,
                threshold=1e-4
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "train_loss",
                    "frequency": 1,
                    "interval": "epoch"
                }
            }

        else:
            raise ValueError(f"Unknown scheduler type: {self.scheduler_type}. "
                             f"Choose from: 'cosine_warmup', 'plateau_warmup', 'onecycle', "
                             f"'cosine', 'plateau'")
