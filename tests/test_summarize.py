"""summarize.py helpers on a synthetic results table."""
import numpy as np
import pandas as pd

from topk.summarize import aggregate, collect_losses, flag_collapsed, load_results, paired_delta


def make_results(path, seeds=(0, 1, 2)):
    rng = np.random.default_rng(0)
    rows = []
    for seed in seeds:
        for fc in ('FC21', 'FC55'):
            for keep in (0.0, 0.5, 1.0):
                masks = ['personal', 'shared'] if keep == 0.5 else ['personal']   # shared skipped at 0 and 1
                for mask in masks:
                    rows.append({'fc': fc, 'test': 'GF', 'mask': mask, 'keep_frac': keep, 'seed': seed,
                                 'test_r2': 0.05 + 0.01 * keep + rng.normal(0, 0.002)})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_shared_rows_filled_and_delta(tmp_path):
    path = tmp_path / 'results.csv'
    make_results(path)
    df = load_results(path)

    # shared rows at 0 and 1 are copies of the personal ones
    for keep in (0.0, 1.0):
        p = df[(df['mask'] == 'personal') & (df['keep_frac'] == keep)].set_index(['fc', 'seed'])['test_r2']
        s = df[(df['mask'] == 'shared') & (df['keep_frac'] == keep)].set_index(['fc', 'seed'])['test_r2']
        assert len(s) == 6 and np.allclose(p.sort_index(), s.sort_index())

    agg = aggregate(df, 'test_r2')
    assert (agg['count'] == 3).all() and len(agg) == 2 * 2 * 3
    assert {'mean', 'std', 'count'} <= set(agg.columns)

    delta = paired_delta(df, 'test_r2')
    assert np.allclose(delta.loc[delta['keep_frac'] == 1.0, 'delta'], 0.0)
    d_agg = aggregate(delta, 'delta')
    assert np.allclose(d_agg.loc[d_agg['keep_frac'] == 1.0, ['mean', 'std']], 0.0)
    assert (d_agg.loc[d_agg['keep_frac'] == 0.0, 'mean'] < 0).all()


def test_flag_collapsed():
    rows = [{'fc': 'FC55', 'test': 'GF', 'mask': 'personal', 'keep_frac': k, 'seed': s, 'val_r2': r, 'test_r2': r,
             'best_epoch': 50, 'epochs_run': 65}
            for k, s, r in [(0.0, 0, 0.030), (0.0, 1, 0.032), (1.0, 0, 0.098), (1.0, 1, 0.031),   # seed 1 collapsed
                            (0.8, 0, 0.097), (0.8, 1, 0.070)]]                                   # 0.070: above midpoint
    # DSST-like: FC adds < MIN_FC_GAIN, so nothing is flagged even though one run is below the others
    rows += [{'fc': 'FC55', 'test': 'DSST', 'mask': 'personal', 'keep_frac': k, 'seed': 0, 'val_r2': r, 'test_r2': r,
              'best_epoch': 50, 'epochs_run': 65} for k, r in [(0.0, 0.204), (1.0, 0.212), (0.8, 0.205)]]
    flagged = flag_collapsed(pd.DataFrame(rows))
    assert flagged[['test', 'keep_frac', 'seed']].values.tolist() == [['GF', 1.0, 1]]
    # No demographics-only reference: skipped
    no_ref = pd.DataFrame(rows)
    assert flag_collapsed(no_ref[no_ref['keep_frac'] > 0]).empty


def test_collect_losses_both_layouts(tmp_path):
    hist = pd.DataFrame({'train_loss': [1.0, 0.9], 'val_loss': [1.1, 1.0], 'lr': [1e-3, 1e-3]})
    sweep_dir = tmp_path / 'FC55' / 'GF' / 'personal' / 'keep080' / 'seed4'
    optuna_dir = tmp_path / 'FC55' / 'GF' / 'personal' / 'keep100'
    for d in (sweep_dir, optuna_dir):
        d.mkdir(parents=True, exist_ok=True)
        hist.to_csv(d / 'losses.csv', index_label='epoch')
    losses = collect_losses(str(tmp_path))
    assert len(losses) == 4 and losses['epoch'].tolist() == [1, 2, 1, 2]
    sweep = losses[losses['keep_frac'] == 0.8]
    assert sweep['seed'].tolist() == [4, 4] and sweep['mask'].iloc[0] == 'personal'
    assert losses.loc[losses['keep_frac'] == 1.0, 'seed'].isna().all()
    assert collect_losses(str(tmp_path / 'empty')).empty
