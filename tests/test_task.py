"""The task must produce exactly the trial that the README describes."""
import torch

from src.task import TaskConfig, accuracy, balanced_batch, make_batch, sample_batch


def config(group_configs, name="random") -> TaskConfig:
    return TaskConfig.from_dict(group_configs[name]["task"])


def test_one_trial_step_by_step(group_configs):
    batch = make_batch(torch.tensor([5]), torch.tensor([-1.0]), config(group_configs))
    #          quiet  cue     delay (5)       response (3)
    cue_in = [0, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    go_in = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
    target = [0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1]
    assert batch.inputs[0, :, 0].tolist() == cue_in
    assert batch.inputs[0, :, 1].tolist() == go_in
    assert batch.targets[0].tolist() == target
    assert batch.response_mask[0].tolist() == [t != 0 for t in target]


def test_short_trials_are_padded_and_masked(group_configs):
    batch = make_batch(torch.tensor([5, 20]), torch.tensor([1.0, 1.0]), config(group_configs))
    assert batch.trial_mask.sum(1).tolist() == [12, 27]
    assert batch.response_mask.sum(1).tolist() == [3, 3]
    assert batch.inputs[0, 12:].abs().sum() == 0


def test_delays_of_each_group(group_configs):
    rng = torch.Generator().manual_seed(0)
    expected = {"random": set(range(5, 21)), "fixed20": {20}, "fixed12": {12}}
    for name, wanted in expected.items():
        batch = sample_batch(4000, config(group_configs, name), rng)
        assert set((batch.trial_mask.sum(1) - 7).tolist()) == wanted
        assert set(batch.cues.tolist()) == {-1.0, 1.0}


def test_accuracy_of_perfect_wrong_and_constant_answers(group_configs):
    batch = balanced_batch(8, 10, config(group_configs))
    assert accuracy(batch.targets, batch) == 1.0
    assert accuracy(-batch.targets, batch) == 0.0
    assert accuracy(torch.ones_like(batch.targets), batch) == 0.5


def test_groups_differ_only_in_delays(group_configs):
    def stripped(cfg):
        task = {k: v for k, v in cfg["task"].items() if "delays" not in k}
        return task, cfg["model"], cfg["training"]
    first, *others = map(stripped, group_configs.values())
    assert all(o == first for o in others)
    assert len({c["group_id"] for c in group_configs.values()}) == 3
