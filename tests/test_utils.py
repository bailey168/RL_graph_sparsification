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
