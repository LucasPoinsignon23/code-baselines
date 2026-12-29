"""
Euler sampler: integrates dz/dt = v(z, t) from noise (t=0) to data (t=1) in fm_num_steps steps. fm_alpha warps the time grid, 1 = uniform, > 1 more steps near t=1.
"""

import torch


class FlowMatchingSampler:
    def __init__(self, model, num_steps: int = 100, alpha: float = 3.0):
        self.model = model
        self.num_steps = num_steps
        self.alpha = alpha
        self.device = next(model.parameters()).device

    def _get_timesteps(self) -> torch.Tensor:
        t = torch.linspace(0.0, 1.0, self.num_steps + 1)
        t_shifted = (self.alpha * t) / (1.0 + (self.alpha - 1.0) * t)
        return t_shifted

    def generate(self, n_samples: int, input_dim: int, num_features: int,
                 show_progress: bool = True, batch_size: int = None) -> torch.Tensor:
        if batch_size is None or batch_size >= n_samples:
            z = torch.randn(n_samples, input_dim, num_features, device=self.device)
            return self._euler(z, show_progress=show_progress)

        chunks = []
        for start in range(0, n_samples, batch_size):
            n = min(batch_size, n_samples - start)
            z = torch.randn(n, input_dim, num_features, device=self.device)
            chunks.append(self._euler(z, show_progress=(show_progress and start == 0)))
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def _euler(self, z: torch.Tensor, show_progress: bool = True) -> torch.Tensor:
        timesteps = self._get_timesteps()

        if show_progress:
            print(f"Starting Flow Matching sampling with {self.num_steps} steps "
                  f"(alpha={self.alpha})...")

        progress_milestones = [0.2, 0.4, 0.6, 0.8, 1.0]
        milestone_idx = 0

        for i, (t_curr, t_next) in enumerate(zip(timesteps[:-1], timesteps[1:])):
            dt = t_next - t_curr

            batch_size = z.shape[0]
            t_tensor = t_curr.expand(batch_size).to(self.device)

            v = self.model(z, t_tensor)

            z = z + dt * v

            if show_progress and milestone_idx < len(progress_milestones):
                current_progress = (i + 1) / self.num_steps
                if current_progress >= progress_milestones[milestone_idx]:
                    pct = int(progress_milestones[milestone_idx] * 100)
                    print(f"Flow Matching: {pct}% complete ({i+1}/{self.num_steps} steps)")
                    milestone_idx += 1

        return z


class FlowMatchingTrainer:
    """Sampler built from the model's own fm_num_steps and fm_alpha."""

    def __init__(self, model):
        self.model = model
        self.sampler = FlowMatchingSampler(
            model,
            num_steps=model.fm_num_steps,
            alpha=model.fm_alpha,
        )

    def generate_samples(self, n_samples: int, show_progress: bool = True,
                         batch_size: int = None) -> torch.Tensor:
        return self.sampler.generate(
            n_samples,
            self.model.input_dim,
            self.model.num_features,
            show_progress=show_progress,
            batch_size=batch_size,
        )
