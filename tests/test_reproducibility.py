"""Same seed, same network. Different seed or group, different network."""
import copy

import numpy as np

from src.model import VanillaRNN
from src.train import stream_seed, train_network


def short(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["training"].update(max_updates=30, extra_updates=5)
    return cfg


def test_same_seed_gives_identical_weights(group_configs):
    cfg = short(group_configs["random"])
    a, b = train_network(cfg, 901), train_network(cfg, 901)
    for name, value in a.net.weights().items():
        assert np.array_equal(value, b.net.weights()[name])
    assert a.curve == b.curve


def test_saving_checkpoints_does_not_change_training(group_configs):
    cfg = short(group_configs["fixed12"])
    a, b = train_network(cfg, 901), train_network(cfg, 901, save_checkpoints=True)
    assert np.array_equal(a.net.weights()["W"], b.net.weights()["W"])
    assert 0 in b.checkpoints and b.total_updates in b.checkpoints


def test_seeds_and_groups_are_independent():
    seeds = {stream_seed(s, g, name) for s in range(1000, 1020) for g in range(3)
             for name in ("init", "trials", "noise")}
    assert len(seeds) == 20 * 3 * 3


def test_failed_networks_are_marked_not_hidden(group_configs):
    cfg = short(group_configs["fixed20"])
    cfg["training"]["criterion"] = 1.01                 # impossible to reach
    result = train_network(cfg, 901)
    assert result.learned is False and result.criterion_update is None
    assert result.total_updates == cfg["training"]["max_updates"]


def test_stop_rule_does_exactly_the_extra_updates(group_configs):
    cfg = short(group_configs["fixed12"])
    cfg["training"]["criterion"] = 0.0                  # reached at the first check
    result = train_network(cfg, 901)
    assert result.criterion_update == cfg["training"]["check_every"]
    assert result.total_updates == result.criterion_update + cfg["training"]["extra_updates"]


def test_saved_weights_rebuild_the_same_network(group_configs):
    net = train_network(short(group_configs["random"]), 901).net
    clone = VanillaRNN.from_weights(net.weights(), net.noise_sd)
    assert all(np.array_equal(net.weights()[k], clone.weights()[k]) for k in net.weights())
