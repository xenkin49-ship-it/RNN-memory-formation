"""Training one network, with a fixed stop rule."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from src.model import VanillaRNN
from src.task import Batch, TaskConfig, accuracy, balanced_batch, sample_batch

# Each use of randomness gets its own stream. Changing how often accuracy is
# checked, for example, can then never change the training itself.
STREAMS = {"init": 0, "trials": 1, "noise": 2, "check": 3, "test": 4, "analysis": 5}


def stream_seed(seed: int, group_id: int, stream: str) -> int:
    """One independent integer seed for each (network seed, group, purpose)."""
    sequence = np.random.SeedSequence([seed, group_id, STREAMS[stream]])
    return int(sequence.generate_state(1, np.uint64)[0]) // 2      # fits a signed 64-bit int


def torch_rng(seed: int, group_id: int, stream: str) -> torch.Generator:
    return torch.Generator().manual_seed(stream_seed(seed, group_id, stream))


def weighted_mse(outputs: Tensor, batch: Batch, response_weight: float) -> Tensor:
    """Mean squared error. The response window counts `response_weight` times more."""
    weights = batch.trial_mask + (response_weight - 1.0) * batch.response_mask
    return (weights * (outputs - batch.targets) ** 2).sum() / weights.sum()


@torch.no_grad()
def accuracy_at_delays(net: VanillaRNN, task: TaskConfig, delays: list[int],
                       n_trials: int, rng: torch.Generator) -> list[float]:
    """Accuracy at each delay, with the recurrent noise on."""
    result = []
    for delay in delays:
        batch = balanced_batch(delay, n_trials, task)
        outputs, _ = net(batch.inputs, rng)
        result.append(accuracy(outputs, batch))
    return result


def is_checkpoint(update: int) -> bool:
    """Dense early, sparse late: every update to 50, every 10 to 200, every 25 to 500,
    then every 100."""
    if update <= 50:
        return True
    if update <= 200:
        return update % 10 == 0
    if update <= 500:
        return update % 25 == 0
    return update % 100 == 0


@dataclass
class TrainResult:
    net: VanillaRNN
    initial_weights: dict[str, np.ndarray]
    learned: bool                # reached the criterion within max_updates
    criterion_update: int | None
    total_updates: int
    final_accuracy: float        # worst criterion delay, after all updates
    curve: list[dict] = field(default_factory=list)
    checkpoints: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)


def train_network(cfg: dict, seed: int, save_checkpoints: bool = False) -> TrainResult:
    """Train one network for group config `cfg` with network seed `seed`.

    Stop rule: when accuracy reaches the criterion on every criterion delay,
    do exactly `extra_updates` more updates, then stop. If the criterion is not
    reached within `max_updates`, stop and mark the network as not learned.
    """
    task = TaskConfig.from_dict(cfg["task"])
    m, t, group_id = cfg["model"], cfg["training"], cfg["group_id"]
    rng = {name: torch_rng(seed, group_id, name) for name in STREAMS}

    net = VanillaRNN(m["n_units"], m["g"], m["noise_sd"], rng["init"])
    optimizer = torch.optim.Adam(net.parameters(), lr=t["learning_rate"])

    def check() -> float:
        return min(accuracy_at_delays(net, task, list(task.criterion_delays),
                                      t["check_trials"], rng["check"]))

    curve: list[dict] = []
    initial_weights = net.weights()
    checkpoints = {0: initial_weights} if save_checkpoints else {}
    criterion_update: int | None = None
    update = 0
    while True:
        # --- one update ---
        batch = sample_batch(t["batch_size"], task, rng["trials"])
        outputs, _ = net(batch.inputs, rng["noise"])
        loss = weighted_mse(outputs, batch, t["response_weight"])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"])
        optimizer.step()
        update += 1

        # --- bookkeeping and stop rule ---
        if save_checkpoints and is_checkpoint(update):
            checkpoints[update] = net.weights()
        if update % t["check_every"] == 0:
            worst = check()
            curve.append({"update": update, "loss": loss.item(), "worst_accuracy": worst})
            if criterion_update is None and worst >= t["criterion"]:
                criterion_update = update
        if criterion_update is not None:
            if update == criterion_update + t["extra_updates"]:
                break
        elif update >= t["max_updates"]:
            break

    if save_checkpoints:
        checkpoints[update] = net.weights()
    return TrainResult(net, initial_weights, criterion_update is not None, criterion_update,
                       update, check(), curve, checkpoints)
