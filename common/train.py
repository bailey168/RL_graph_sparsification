import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm.auto import tqdm

from common.utils import EarlyStopping, calc_r2_corr


def get_optimizer_params(model, weight_decay):
    """No weight decay on biases and norm layers (as in the notebook)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if 'bias' in name.lower() or 'norm' in name.lower() else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def make_scheduler(optimizer, max_epochs, warmup_epochs):
    """Linear warmup followed by cosine decay, stepped once per epoch."""
    warmup_epochs = min(warmup_epochs, max_epochs - 1)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, max_epochs - warmup_epochs))
    if warmup_epochs <= 0:
        return cosine
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def train_epoch(model, loader, optimizer, criterion, device):
    """Mean train loss. The per-batch sum is kept as a float64 tensor (same IEEE ops and order as summing
    Python floats) so there is one host sync per epoch instead of one per batch."""
    model.train()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.detach().double() * data.num_graphs
    return total_loss.item() / len(loader.dataset)


@torch.no_grad()
def eval_loss(model, loader, criterion, device):
    """Mean loss only (the per-epoch val pass); same value as predict()[0] without copying outputs to the host."""
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    for data in loader:
        data = data.to(device)
        total_loss += criterion(model(data), data.y.view(-1)).double() * data.num_graphs
    return total_loss.item() / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, criterion, device):
    """Returns (mean loss on scaled target, scaled preds, scaled actuals, eids)."""
    model.eval()
    total_loss = 0.0
    preds, actuals, eids = [], [], []
    for data in loader:
        data = data.to(device)
        out = model(data)
        total_loss += criterion(out, data.y.view(-1)).item() * data.num_graphs
        preds.append(out.cpu().view(-1).numpy())
        actuals.append(data.y.cpu().view(-1).numpy())
        eids.append(data.eid.cpu().view(-1).numpy())
    return (total_loss / len(loader.dataset), np.concatenate(preds),
            np.concatenate(actuals), np.concatenate(eids))


def evaluate(model, loader, criterion, device, y_preprocessor):
    """Metrics on the original target scale."""
    _, preds, actuals, eids = predict(model, loader, criterion, device)
    preds = y_preprocessor.inverse_transform(preds.reshape(-1, 1)).flatten()
    actuals = y_preprocessor.inverse_transform(actuals.reshape(-1, 1)).flatten()
    metrics = {
        'r2': float(r2_score(actuals, preds)),
        'r2_corr': calc_r2_corr(actuals, preds),
        'mae': float(mean_absolute_error(actuals, preds)),
        'rmse': float(np.sqrt(mean_squared_error(actuals, preds))),
    }
    return metrics, actuals, preds, eids


def fit(model, loaders, train_cfg, device, y_preprocessor, epoch_callback=None):
    """Train with early stopping on val MSE, restore the best weights, and evaluate all splits.

    epoch_callback(epoch, train_loss, val_loss), if given, is called after every epoch. It may raise to
    abort training (e.g. optuna.TrialPruned for hyperparameter search).
    """
    start = time.time()
    model = model.to(device)
    fwd_model = torch.compile(model, dynamic=True) if train_cfg['compile'] else model

    optimizer = torch.optim.AdamW(get_optimizer_params(model, train_cfg['weight_decay']), lr=train_cfg['lr'])
    scheduler = make_scheduler(optimizer, train_cfg['max_epochs'], train_cfg['warmup_epochs'])
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(train_cfg['early_stop_patience'], train_cfg['early_stop_min_delta'],
                                   train_cfg.get('early_stop_min_epochs', 0))

    train_losses, val_losses, lrs = [], [], []
    with tqdm(range(1, train_cfg['max_epochs'] + 1), desc="Epochs", leave=False) as pbar:
        for epoch in pbar:
            train_loss = train_epoch(fwd_model, loaders['train'], optimizer, criterion, device)
            lrs.append(optimizer.param_groups[0]['lr'])
            scheduler.step()
            val_loss = eval_loss(fwd_model, loaders['val'], criterion, device)

            if not (np.isfinite(train_loss) and np.isfinite(val_loss)):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} (train={train_loss}, val={val_loss})")

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            pbar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}", es=early_stopping.counter, refresh=False)

            if epoch_callback is not None:
                epoch_callback(epoch, train_loss, val_loss)
            if early_stopping.step(val_loss, model, epoch):
                break

    model.load_state_dict(early_stopping.best_state)

    metrics, test_out = {}, None
    for name in ('train', 'val', 'test'):
        split_metrics, actuals, preds, eids = evaluate(model, loaders[name], criterion, device, y_preprocessor)
        metrics.update({f'{name}_{k}': v for k, v in split_metrics.items()})
        if name == 'test':
            test_out = {'eid': eids, 'actual': actuals, 'predicted': preds}

    return {
        'metrics': metrics,
        'best_epoch': early_stopping.best_epoch,
        'best_val_loss': float(early_stopping.best_loss),
        'epochs_run': len(train_losses),
        'history': {'train_loss': train_losses, 'val_loss': val_losses, 'lr': lrs},
        'test_predictions': test_out,
        'minutes': (time.time() - start) / 60.0,
    }


def escaped_plateau(val_losses, ref_epochs=15, min_drop=0.02):
    """True if the run left the demographics-only plateau: its best val loss is at least min_drop below its best val
    loss over the first ref_epochs epochs.

    GATv2 runs fit the demographics within ~5 epochs and only later start using FC. On the top-K v2 GF runs
    (PLAN.md, 2026-12-06) this drop was 0.003-0.006 for keep 0.0 runs and for the collapsed run, and >= 0.042 for every
    healthy run (keep 0.2-1.0, the RL predictor and final GNNs), so 0.02 separates them. A run no longer than
    ref_epochs can't be judged and counts as escaped (no retry).
    """
    val_losses = np.asarray(val_losses, dtype=float)
    if len(val_losses) <= ref_epochs:
        return True
    return bool(val_losses[:ref_epochs].min() - val_losses.min() >= min_drop)


def retry_settings(train_cfg):
    """training.collapse_retry with defaults; max_retries 0 (or no block) turns the retry off."""
    c = dict(train_cfg.get('collapse_retry') or {})
    return {'max_retries': int(c.get('max_retries', 0)), 'ref_epochs': int(c.get('ref_epochs', 15)),
            'min_drop': float(c.get('min_drop', 0.02))}


RETRY_SEED_STRIDE = 1000   # attempt a trains with seed + 1000·a (the data split is fixed by the caller)


def fit_with_retry(build, train_cfg, device, y_preprocessor, seed, expect_fc=True):
    """fit(), retried with a new initialisation seed when the run never left the demographics plateau.

    build(attempt_seed) must seed everything with attempt_seed and return (model, loaders); the data split must not
    depend on it. Attempts stop as soon as one escapes the plateau (escaped_plateau), when expect_fc is False (e.g.
    keep 0.0: no FC to use) or after training.collapse_retry.max_retries retries. Returns (model, result) of the attempt
    with the lowest best val loss, so a retry never gives a worse model; result gains 'attempts', 'escaped_plateau'
    (of the returned attempt), 'first_best_val_loss' and 'minutes' summed over attempts.
    """
    settings = retry_settings(train_cfg)
    best = None
    first_loss, minutes = None, 0.0
    for attempt in range(settings['max_retries'] + 1):
        attempt_seed = seed + RETRY_SEED_STRIDE * attempt
        model, loaders = build(attempt_seed)
        result = fit(model, loaders, train_cfg, device, y_preprocessor)
        escaped = escaped_plateau(result['history']['val_loss'], settings['ref_epochs'], settings['min_drop'])
        result.update(escaped_plateau=escaped, attempt_seed=attempt_seed)
        minutes += result['minutes']
        if first_loss is None:
            first_loss = result['best_val_loss']
        if best is None or result['best_val_loss'] < best[1]['best_val_loss']:
            if best is not None:
                best[0].cpu()
            best = (model, result)
        else:
            model.cpu()
        attempts = attempt + 1
        if escaped or not expect_fc:
            break
        if attempt < settings['max_retries']:
            print(f"  Run stayed on the demographics plateau (best val loss {result['best_val_loss']:.4f}); "
                  f"retrying with seed {seed + RETRY_SEED_STRIDE * (attempt + 1)}", flush=True)
    model, result = best
    result.update(attempts=attempts, first_best_val_loss=first_loss, minutes=minutes)
    return model, result
