"""The working-memory task.

One trial, step by step:
    quiet (2) -> cue of +1 or -1 (2) -> delay (D steps of silence) -> response (3)
The go signal is on for one step only: the first step of the response window.
The network must output 0 until go, and then the cue value.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TaskConfig:
    quiet_steps: int
    cue_steps: int
    response_steps: int
    delays: tuple[int, ...]            # delays used in training
    criterion_delays: tuple[int, ...]  # delays checked by the stop rule

    @classmethod
    def from_dict(cls, d: dict) -> "TaskConfig":
        return cls(d["quiet_steps"], d["cue_steps"], d["response_steps"],
                   tuple(d["delays"]), tuple(d["criterion_delays"]))


@dataclass(frozen=True)
class Batch:
    """B trials padded to the longest one (T steps)."""
    inputs: Tensor         # (B, T, 2): channel 0 = cue, channel 1 = go
    targets: Tensor        # (B, T)
    response_mask: Tensor  # (B, T): True inside the response window
    trial_mask: Tensor     # (B, T): True inside the trial, False in the padding
    cues: Tensor           # (B,): +1 or -1


def make_batch(delays: Tensor, cues: Tensor, cfg: TaskConfig) -> Batch:
    """Build trials with the given delay and cue for each row."""
    n_trials = len(delays)
    go_step = cfg.quiet_steps + cfg.cue_steps + delays          # (B,)
    trial_end = go_step + cfg.response_steps
    time = torch.arange(int(trial_end.max())).unsqueeze(0)      # (1, T)
    go, end = go_step.unsqueeze(1), trial_end.unsqueeze(1)      # (B, 1)

    in_cue = (time >= cfg.quiet_steps) & (time < cfg.quiet_steps + cfg.cue_steps)
    response_mask = (time >= go) & (time < end)
    trial_mask = time < end

    inputs = torch.zeros(n_trials, time.shape[1], 2)
    inputs[:, :, 0] = in_cue * cues.unsqueeze(1)
    inputs[:, :, 1] = (time == go).float()
    targets = response_mask * cues.unsqueeze(1)
    return Batch(inputs, targets, response_mask, trial_mask, cues)


def sample_batch(n_trials: int, cfg: TaskConfig, rng: torch.Generator) -> Batch:
    """Random training batch. Every trial draws its own delay and its own cue."""
    options = torch.tensor(cfg.delays)
    delays = options[torch.randint(len(options), (n_trials,), generator=rng)]
    cues = 2.0 * torch.randint(2, (n_trials,), generator=rng) - 1.0
    return make_batch(delays, cues, cfg)


def balanced_batch(delay: int, n_trials: int, cfg: TaskConfig) -> Batch:
    """Test batch at one delay, half +1 cues and half -1 cues."""
    cues = torch.ones(n_trials)
    cues[n_trials // 2:] = -1.0
    return make_batch(torch.full((n_trials,), delay), cues, cfg)


def accuracy(outputs: Tensor, batch: Batch) -> float:
    """Fraction of trials whose mean output in the response window has the cue's sign.

    Chance level is 0.5.
    """
    mask = batch.response_mask
    mean_response = (outputs * mask).sum(1) / mask.sum(1)
    return float((torch.sign(mean_response) == batch.cues).float().mean())
