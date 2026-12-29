"""
Runs the four generation metrics every `eval_every` epochs, with the same protocol as evaluate.py and results go to metrics_history.json.
"""

import sys
import json
import time
import numpy as np
import torch
import pytorch_lightning as pl
from pathlib import Path


class InlineEvalCallback(pl.Callback):

    def __init__(self, data_module, experiment_dir, eval_every, iterations):
        super().__init__()
        self.data_module    = data_module
        self.experiment_dir = Path(experiment_dir)
        self.eval_every     = eval_every
        self.iterations     = iterations
        self.history_path   = self.experiment_dir / "metrics_history.json"

        self.real_data = data_module.raw_data_tensor.numpy()
        self.n_real    = len(self.real_data)

        src_dir  = Path(__file__).parent.parent
        eval_dir = src_dir / "evaluation"
        for p in [str(src_dir), str(eval_dir)]:
            if p not in sys.path:
                sys.path.insert(0, p)

    def _align_and_scale(self, real, generated):
        num_samples = min(len(real), len(generated))
        real_idx = np.random.choice(len(real),      num_samples, replace=False)
        gen_idx  = np.random.choice(len(generated), num_samples, replace=False)
        real      = real[real_idx]
        generated = generated[gen_idx]
        data_min  = np.min(real, axis=(0, 1), keepdims=True)
        data_max  = np.max(real, axis=(0, 1), keepdims=True)
        denom     = np.where((data_max - data_min) == 0, 1.0, (data_max - data_min))
        real      = (real      - data_min) / denom
        generated = (generated - data_min) / denom
        return real, generated, num_samples

    def _generate(self, pl_module):
        from training import FlowMatchingTrainer
        pl_module.eval()
        with torch.no_grad(), pl_module.ema_scope():
            trainer_util = FlowMatchingTrainer(pl_module)
            wavelet = trainer_util.generate_samples(self.n_real, show_progress=False)
            ts = pl_module.coeffs_to_timeseries(wavelet)
        pl_module.train()
        return ts.cpu().numpy()

    # a failed metric run is dropped so that it does not kill the training

    def _discriminative(self, real, fake):
        from evaluation import discriminative_score_metrics, display_scores
        scores = []
        for i in range(self.iterations):
            try:
                s, _, _ = discriminative_score_metrics(real, fake)
                scores.append(float(s))
                print(f"    Iter {i}: {s:.6f}")
            except Exception as e:
                print(f"    [discriminative] iter {i} failed: {e}")
        if not scores:
            return {}
        display_scores(scores)
        return {"discriminative_mean": float(np.mean(scores)),
                "discriminative_std":  float(np.std(scores)),
                "discriminative_runs": scores}

    def _predictive(self, real, fake):
        from evaluation import predictive_score_metrics, display_scores
        scores = []
        for i in range(self.iterations):
            try:
                s = predictive_score_metrics(real, fake)
                scores.append(float(s))
                print(f"    Iter {i}: {s:.6f}")
            except Exception as e:
                print(f"    [predictive] iter {i} failed: {e}")
        if not scores:
            return {}
        display_scores(scores)
        return {"predictive_mean": float(np.mean(scores)),
                "predictive_std":  float(np.std(scores)),
                "predictive_runs": scores}

    def _context_fid(self, real, fake):
        from evaluation import Context_FID, display_scores
        scores = []
        for i in range(self.iterations):
            try:
                s = Context_FID(real, fake)
                scores.append(float(s))
                print(f"    Iter {i}: {s:.6f}")
            except Exception as e:
                print(f"    [context_fid] iter {i} failed: {e}")
        if not scores:
            return {}
        display_scores(scores)
        return {"context_fid_mean": float(np.mean(scores)),
                "context_fid_std":  float(np.std(scores)),
                "context_fid_runs": scores}

    def _cross_correlation(self, real, fake, num_samples):
        from evaluation import CrossCorrelLoss, display_scores
        x_real = torch.from_numpy(real).float()
        x_fake = torch.from_numpy(fake).float()
        size   = min(1000, num_samples)
        scores = []
        for i in range(self.iterations):
            try:
                real_idx = np.random.randint(0, x_real.shape[0], size=(size,))
                fake_idx = np.random.randint(0, x_fake.shape[0], size=(size,))
                corr = CrossCorrelLoss(x_real[real_idx], name="CrossCorrelLoss")
                loss = corr.compute(x_fake[fake_idx])
                scores.append(float(loss.item()))
                print(f"    Iter {i}: {loss.item():.6f}")
            except Exception as e:
                print(f"    [cross_correlation] iter {i} failed: {e}")
        if not scores:
            return {}
        display_scores(scores)
        return {"cross_correlation_mean": float(np.mean(scores)),
                "cross_correlation_std":  float(np.std(scores)),
                "cross_correlation_runs": scores}

    def _load_history(self):
        if self.history_path.exists():
            try:
                return json.load(open(self.history_path))
            except Exception:
                return []
        return []

    def _save_history(self, history):
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "w") as f:
            json.dump(history, f, indent=2)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = pl_module.current_epoch + 1
        if self.eval_every <= 0 or epoch % self.eval_every != 0:
            return
        if not trainer.is_global_zero:
            return

        print(f"\n{'='*60}")
        print(f"Inline evaluation at epoch {epoch}")
        print(f"{'='*60}")
        t0 = time.time()

        print(f"  Generating {self.n_real} samples (Flow Matching Euler ODE)...")
        generated = self._generate(pl_module)

        # free the GPU for the metric models
        if torch.cuda.is_available():
            pl_module.cpu()
            torch.cuda.empty_cache()

        real_scaled, fake_scaled, num_samples = self._align_and_scale(
            self.real_data, generated)
        print(f"  After alignment: {real_scaled.shape}")

        record = {"epoch": epoch}

        print(f"  --- Discriminative Score ({self.iterations} runs) ---")
        record.update(self._discriminative(real_scaled, fake_scaled))

        print(f"  --- Predictive Score ({self.iterations} runs) ---")
        record.update(self._predictive(real_scaled, fake_scaled))

        print(f"  --- Context-FID ({self.iterations} runs) ---")
        record.update(self._context_fid(real_scaled, fake_scaled))

        print(f"  --- Cross-Correlation ({self.iterations} runs) ---")
        record.update(self._cross_correlation(real_scaled, fake_scaled, num_samples))

        record["eval_time_s"] = round(time.time() - t0, 1)

        if torch.cuda.is_available():
            pl_module.cuda()

        history = self._load_history()
        history.append(record)
        self._save_history(history)

        parts = []
        for k, label in [("discriminative_mean", "Disc"), ("predictive_mean", "Pred"),
                          ("context_fid_mean", "CFID"), ("cross_correlation_mean", "XCorr")]:
            if k in record:
                std = record.get(k.replace("_mean", "_std"), 0)
                parts.append(f"{label}={record[k]:.4f}±{std:.4f}")
        parts.append(f"[{record['eval_time_s']}s]")
        print("  " + "  |  ".join(parts))
        print(f"  Saved to {self.history_path}\n")
