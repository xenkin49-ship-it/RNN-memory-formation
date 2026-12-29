"""The network: a vanilla tanh RNN with a linear readout.

    h(t+1) = tanh( W h(t) + W_in x(t) + b + noise )
    y(t+1) = w_out . h(t+1) + c
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class VanillaRNN(nn.Module):
    N_INPUTS = 2

    def __init__(self, n_units: int, g: float, noise_sd: float, rng: torch.Generator):
        super().__init__()
        self.n_units = n_units
        self.noise_sd = noise_sd

        def normal(sd: float, *shape: int) -> nn.Parameter:
            return nn.Parameter(sd * torch.randn(*shape, generator=rng))

        # W ~ N(0, g^2/N): g sets how strongly the untrained network drives itself.
        self.W = normal(g / n_units ** 0.5, n_units, n_units)
        self.W_in = normal(1.0 / self.N_INPUTS ** 0.5, n_units, self.N_INPUTS)
        self.w_out = normal(1.0 / n_units ** 0.5, n_units)
        self.b = nn.Parameter(torch.zeros(n_units))
        self.c = nn.Parameter(torch.zeros(()))

    def forward(self, inputs: Tensor, noise_rng: torch.Generator | None = None,
                ) -> tuple[Tensor, Tensor]:
        """Run from h = 0. Returns outputs (B, T) and states (B, T, N).

        Noise is on only if a generator is given.
        """
        n_trials, n_steps, _ = inputs.shape
        drive = inputs @ self.W_in.T + self.b                      # (B, T, N)
        if noise_rng is not None and self.noise_sd > 0:
            drive = drive + self.noise_sd * torch.randn(drive.shape, generator=noise_rng)
        h = torch.zeros(n_trials, self.n_units)
        states = []
        for step_drive in drive.unbind(1):
            h = torch.tanh(h @ self.W.T + step_drive)
            states.append(h)
        states = torch.stack(states, dim=1)
        return states @ self.w_out + self.c, states

    def weights(self) -> dict[str, np.ndarray]:
        """All parameters as numpy arrays (copies)."""
        return {name: p.detach().numpy().copy() for name, p in self.named_parameters()}

    @classmethod
    def from_weights(cls, weights: dict[str, np.ndarray], noise_sd: float) -> "VanillaRNN":
        """Rebuild a trained network from saved arrays."""
        net = cls(weights["W"].shape[0], 1.0, noise_sd, torch.Generator())
        with torch.no_grad():
            for name, p in net.named_parameters():
                p.copy_(torch.as_tensor(np.asarray(weights[name])))
        return net
