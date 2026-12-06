"""EarlyStopping: patience plus a minimum number of epochs (runs must get past the demographics-only plateau)."""
import torch.nn as nn

from common.utils import EarlyStopping


def run(stopper, losses):
    """Feed losses for epochs 1..n; return the epoch at which it says stop (None if it never does)."""
    model = nn.Linear(1, 1)
    for epoch, loss in enumerate(losses, start=1):
        nn.init.constant_(model.weight, float(epoch))   # the state at each epoch is identifiable
        if stopper.step(loss, model, epoch):
            return epoch
    return None


def test_min_epochs_delays_stop_but_keeps_best():
    losses = [1.0, 0.9] + [0.95] * 20   # best at epoch 2, flat after
    assert run(EarlyStopping(patience=2), losses) == 4   # no minimum: stops 2 epochs after the best
    stopper = EarlyStopping(patience=2, min_epochs=10)
    assert run(stopper, losses) == 10                     # counter reached 2 at epoch 4, but not before epoch 10
    assert stopper.best_epoch == 2 and stopper.best_loss == 0.9
    assert stopper.best_state['weight'].item() == 2.0     # the best epoch's weights, restored by fit()


def test_patience_still_applies_after_min_epochs():
    losses = [1.0 - 0.01 * e for e in range(12)] + [0.5] * 20   # improves until epoch 13, then flat
    stopper = EarlyStopping(patience=5, min_epochs=3)
    assert run(stopper, losses) == 18 and stopper.best_epoch == 13


def test_improvement_after_minimum_resets_counter():
    # A late escape from the plateau (epoch 8) is caught because the run is still going at the minimum
    losses = [1.0] + [1.0] * 6 + [0.8] + [0.8] * 10
    assert run(EarlyStopping(patience=3), losses) == 4           # old rule: stopped on the plateau
    assert run(EarlyStopping(patience=3, min_epochs=6), losses) == 6   # a minimum below the escape doesn't help
    stopper = EarlyStopping(patience=3, min_epochs=8)
    assert run(stopper, losses) == 11 and stopper.best_epoch == 8


# ---- Collapse retry (common.train.escaped_plateau / fit_with_retry) ----
import pytest   # noqa: E402

import common.train as train_mod   # noqa: E402
from common.train import escaped_plateau, fit_with_retry   # noqa: E402

PLATEAU = [1.2, 1.0] + [0.97] * 13 + [0.966] * 100        # keep 0.0-like / collapsed: drop 0.004
ESCAPE = [1.2, 1.0] + [0.97] * 13 + [0.94, 0.92] + [0.91] * 98   # leaves the plateau after epoch 15: drop 0.06


def test_escaped_plateau():
    assert not escaped_plateau(PLATEAU, ref_epochs=15, min_drop=0.02)
    assert escaped_plateau(ESCAPE, ref_epochs=15, min_drop=0.02)
    assert escaped_plateau(PLATEAU[:15], ref_epochs=15, min_drop=0.02)   # too short to judge: no retry
    assert escaped_plateau([1.0, 0.99, 0.98], ref_epochs=15, min_drop=0.02)


def fake_fit(histories):
    """Stand-in for common.train.fit returning the given val-loss histories in turn."""
    calls = []

    def fit(model, loaders, train_cfg, device, y_pre):
        val = histories[len(calls)]
        calls.append(model)
        return {'best_val_loss': min(val), 'history': {'val_loss': val}, 'minutes': 1.0, 'metrics': {}}
    return fit, calls


def retry_cfg(max_retries):
    return {'collapse_retry': {'max_retries': max_retries, 'ref_epochs': 15, 'min_drop': 0.02}}


def build_recorder():
    seeds = []

    def build(seed):
        seeds.append(seed)
        return nn.Linear(1, 1), None
    return build, seeds


def test_retry_once_on_plateau_and_keep_better(monkeypatch):
    fit, calls = fake_fit([PLATEAU, ESCAPE])
    monkeypatch.setattr(train_mod, 'fit', fit)
    build, seeds = build_recorder()
    model, result = fit_with_retry(build, retry_cfg(1), 'cpu', None, seed=4)
    assert seeds == [4, 1004] and model is calls[1]
    assert result['attempts'] == 2 and result['escaped_plateau'] and result['attempt_seed'] == 1004
    assert result['first_best_val_loss'] == pytest.approx(0.966) and result['minutes'] == 2.0


def test_retry_keeps_first_when_retry_is_worse(monkeypatch):
    worse = [1.2, 1.0] + [0.98] * 113
    fit, calls = fake_fit([PLATEAU, worse])
    monkeypatch.setattr(train_mod, 'fit', fit)
    build, seeds = build_recorder()
    model, result = fit_with_retry(build, retry_cfg(1), 'cpu', None, seed=0)
    assert seeds == [0, 1000] and model is calls[0]          # max_retries reached; the better (first) attempt is kept
    assert result['attempts'] == 2 and not result['escaped_plateau'] and result['attempt_seed'] == 0


@pytest.mark.parametrize('histories, max_retries, expect_fc', [
    ([ESCAPE], 1, True),      # escaped: no retry
    ([PLATEAU], 1, False),    # keep 0.0: no FC, a plateau is expected
    ([PLATEAU], 0, True),     # retry off (GCN base config)
])
def test_no_retry(monkeypatch, histories, max_retries, expect_fc):
    fit, _ = fake_fit(histories)
    monkeypatch.setattr(train_mod, 'fit', fit)
    build, seeds = build_recorder()
    _, result = fit_with_retry(build, retry_cfg(max_retries), 'cpu', None, seed=2, expect_fc=expect_fc)
    assert seeds == [2] and result['attempts'] == 1


def test_no_retry_block_means_off(monkeypatch):
    fit, _ = fake_fit([PLATEAU])
    monkeypatch.setattr(train_mod, 'fit', fit)
    build, seeds = build_recorder()
    fit_with_retry(build, {}, 'cpu', None, seed=0)
    assert seeds == [0]
