"""Run many RL variants (hyperparameters, pipeline, structure, action) × sparsity λ with one command each, and compare
them (PLAN.md "Change (2026-12-06): RL variant sweep").

Variants, seeds and λ values are listed in configs/rl_variants.yaml, the sweep's switchboard:
  groups:      each set of tests on / off (a variant's `group`); `base` has no group and always runs (the reference)
  enabled:     a single variant on / off (default on)
  lambdas:     the default λ grid; a variant may list its own `lambdas`
Command-line overrides for quick runs (pass the same ones to list / predictors / run / summary, since run indices
depend on what is on): --groups G [G ...] (only these groups), --only V [V ...] (only these variants, plus base),
--lambdas L [L ...] (replaces the default grid; variants with their own `lambdas` keep them).
One run = one (variant, seed, λ): stage 1 (shared,
see below), then rl/train_agent.py and rl/final_gnn.py with the variant's overrides and rl.sparsity_lambda=λ. Layout:
{root}/{variant}/seed{seed}/ is an ordinary rl/ output_dir, so the λ runs of a variant land in its
{FC}/{TEST}/lam{λ}/ folders and its results.csv / summary/ (rl/summarize.py) as usual. Variants whose stage-1 settings
are identical share one reward predictor in {root}/_predictors/<hash>/ (paths.predictor_dir), so train those first.

    python rl/sweep.py list                          # what is on, runs (index, variant, seed, λ), predictor groups
    python rl/sweep.py predictors [--index I]        # stage 1 for every predictor group (or group I)
    python rl/sweep.py run --index I                 # one run (e.g. I = $SLURM_ARRAY_TASK_ID)
    python rl/sweep.py run --variant stop_median --seed 0 --lam 0.02
    python rl/sweep.py summary                       # {root}/summary/sweep_summary*.csv, exported aggregate-only

Any of them takes --tests / --fc / --max-subjects, and extra --set overrides applied to every run (smoke tests).
Shared predictors: `list` and `summary` show each predictor's predictor_uses_fc check (rl/predictor.py). A predictor
that barely uses FC gives the agent no edge signal, so every run on it is invalid (summary warns).
Finished stages are skipped, so a crashed or timed-out run can simply be resubmitted.
Participant data: runs never export (paths.export_dir=null); `summary` exports only the aggregate sweep tables through
common/export_results.py, to {export_dir}/{basename(root)}/summary/.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.config import load_config
from common.export_results import auto_export
from rl.setup import lambda_tag
from rl.summarize import topk_results_path

# Config keys that only affect stages 2-3 (or bookkeeping): leaving them out of the hash lets runs that differ only
# in these share one predictor. Anything else (model, training, rl.seed, rl.n_steps, ...) gets its own predictor.
NOT_PREDICTOR = ('rl.ppo', 'rl.policy', 'rl.greedy_stop', 'rl.fixed_keep', 'rl.sparsity_lambda',
                 'paths.output_dir', 'paths.predictor_dir', 'paths.topk_results', 'paths.export_dir', 'sweep')


def on(value):
    """YAML on/off/true/false (PyYAML reads on/off as booleans; strings are accepted too)."""
    if isinstance(value, str):
        return value.lower() in ('on', 'true', 'yes', '1')
    return bool(value)


def load_sweep(path, groups=None, only=None, lambdas=None):
    """Variants file, with the group / enabled switches applied. Each kept variant is normalised to
    {'group': ..., 'set': [KEY=VALUE, ...], 'lambdas': [...]}; switched-off variants go to sweep['off'] {name: reason}.

    groups / only / lambdas: the --groups / --only / --lambdas command-line overrides (None = use the file).
    """
    with open(path) as f:
        sweep = yaml.safe_load(f)
    group_on = {g: on(v) for g, v in (sweep.get('groups') or {}).items()}
    if groups is not None:
        unknown = set(groups) - set(group_on)
        if unknown:
            raise ValueError(f"Unknown group(s) {sorted(unknown)}; the file has {sorted(group_on)}")
        group_on = {g: g in groups for g in group_on}
    if only is not None:
        unknown = set(only) - set(sweep['variants'])
        if unknown:
            raise ValueError(f"Unknown variant(s) {sorted(unknown)}")
    default_lams = list(lambdas) if lambdas is not None else sweep['lambdas']
    variants, off = {}, {}
    for name, spec in sweep['variants'].items():
        if isinstance(spec, list):
            spec = {'set': spec}
        if not isinstance(spec, dict) or not isinstance(spec.get('set', []), list):
            raise ValueError(f"Variant {name!r}: expected a list of KEY=VALUE overrides or {{set: [...], lambdas: [...]}}")
        group = spec.get('group')
        if group is not None and group not in group_on:
            raise ValueError(f"Variant {name!r}: group {group!r} is not in groups: {sorted(group_on)}")
        if name == 'base':
            if group is not None or not on(spec.get('enabled', True)):
                raise ValueError("Variant 'base' is the reference: no group, and it cannot be switched off")
        elif not on(spec.get('enabled', True)):
            off[name] = 'enabled: off'
            continue
        elif group is not None and not group_on[group]:
            off[name] = f'group {group} off'
            continue
        elif only is not None and name not in only:
            off[name] = 'not in --only'
            continue
        variants[name] = {'group': group, 'set': spec.get('set', []), 'lambdas': spec.get('lambdas', default_lams)}
    sweep.update(variants=variants, off=off, groups=group_on, lambdas=default_lams)
    return sweep


def runs(sweep):
    """[(variant, seed, λ)] in a fixed order: seed, then variant, then λ."""
    return [(name, seed, lam) for seed in sweep['seeds'] for name, v in sweep['variants'].items()
            for lam in v['lambdas']]


def run_dir(sweep, variant, seed):
    return os.path.join(sweep['root'], variant, f'seed{seed}')


def predictor_key(sweep, overrides):
    cfg = load_config(os.path.join(ROOT, sweep['config']), overrides)
    for key in NOT_PREDICTOR:
        *parents, leaf = key.split('.')
        node = cfg
        for part in parents:
            node = node.get(part, {})
        node.pop(leaf, None)
    blob = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def run_overrides(sweep, variant, seed, lam, extra=()):
    """Full override list of one run and its shared predictor dir. Runs never export (export_dir=null)."""
    overrides = [*sweep.get('common', []), *sweep['variants'][variant]['set'], f'rl.seed={seed}',
                 f'rl.sparsity_lambda={lam}', *extra]
    pred_dir = os.path.join(sweep['root'], '_predictors', predictor_key(sweep, overrides))
    return [*overrides, f"paths.output_dir={run_dir(sweep, variant, seed)}", f"paths.predictor_dir={pred_dir}",
            'paths.export_dir=null'], pred_dir


def predictor_groups(sweep, extra=()):
    """{predictor_dir: first (variant, seed, λ) that uses it}, in run order."""
    groups = {}
    for run in runs(sweep):
        groups.setdefault(run_overrides(sweep, *run, extra)[1], run)
    return groups


def stage_cmd(script, sweep, overrides, args):
    cmd = [sys.executable, os.path.join(ROOT, 'rl', script), '--config', os.path.join(ROOT, sweep['config'])]
    if args.tests:
        cmd += ['--tests', *args.tests]
    if args.fc:
        cmd += ['--fc', *args.fc]
    if args.max_subjects:
        cmd += ['--max-subjects', str(args.max_subjects)]
    return cmd + ['--set', *overrides]


def run_stage(cmd, extra):
    cmd = cmd + extra
    print('$ ' + ' '.join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=ROOT).returncode
    if code:
        sys.exit(code)


def run_predictor(sweep, run, args):
    overrides, pred_dir = run_overrides(sweep, *run, args.set)
    # Stage 1 writes splits/ and preprocessors.pkl next to the predictor: run it with output_dir = the shared dir
    run_stage(stage_cmd('predictor.py', sweep, [*overrides, f'paths.output_dir={pred_dir}'], args), args.epochs)


def predictor_status(pred_dir, fc, test):
    """The shared predictor's FC check from {pred_dir}/{FC}/{TEST}/predictor/metrics.json ({} if not trained yet)."""
    path = os.path.join(pred_dir, fc, test, 'predictor', 'metrics.json')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        m = json.load(f)
    return {'predictor_uses_fc': m.get('predictor_uses_fc'),
            'predictor_test_r2_full_graph': m.get('test_r2_full_graph'),
            'predictor_test_r2_empty_graph': m.get('test_r2_empty_graph')}


def cmd_list(sweep, args):
    groups = predictor_groups(sweep, args.set)
    group_index = {d: i for i, d in enumerate(groups)}
    print("Groups: " + ', '.join(f"{g} {'on' if v else 'off'}" for g, v in sweep['groups'].items()))
    print(f"Variants on ({len(sweep['variants'])}): {', '.join(sweep['variants'])}")
    if sweep['off']:
        print(f"Variants off ({len(sweep['off'])}): " + ', '.join(f'{n} ({why})' for n, why in sweep['off'].items()))
    print(f"Default λ grid: {sweep['lambdas']}")
    print(f"{len(runs(sweep))} runs (index: variant, seed, λ -> predictor group):")
    for i, run in enumerate(runs(sweep)):
        variant, seed, lam = run
        pred_dir = run_overrides(sweep, *run, args.set)[1]
        print(f"  {i:3d}: {variant:<20} seed {seed}  λ {lam:<6g} -> predictor {group_index[pred_dir]}  "
              f"{' '.join(sweep['variants'][variant]['set'])}")
    print(f"{len(groups)} predictor groups (train these first: python rl/sweep.py predictors [--index I]):")
    base = load_config(os.path.join(ROOT, sweep['config']), [*sweep.get('common', []), *args.set])
    fcs = args.fc or base['sweep'].get('fc') or list(base['fc_types'])
    tests = args.tests or base['sweep'].get('tests') or list(base['tests'])
    for i, (pred_dir, (variant, seed, _)) in enumerate(groups.items()):
        checks = []
        for fc in fcs:
            for test in tests:
                st = predictor_status(pred_dir, fc, test)
                if st:
                    checks.append(f"{fc}|{test} uses FC: {st['predictor_uses_fc']} (test R² full "
                                  f"{st['predictor_test_r2_full_graph']:.4f}, empty {st['predictor_test_r2_empty_graph']:.4f})")
        print(f"  {i:3d}: {pred_dir}  (as in {variant}, seed {seed})" + (f"  [{'; '.join(checks)}]" if checks else ''))


def cmd_predictors(sweep, args):
    groups = list(predictor_groups(sweep, args.set).values())
    for run in groups if args.index is None else [groups[args.index]]:
        print(f"\n##### predictor for {run[0]} (seed {run[1]})", flush=True)
        run_predictor(sweep, run, args)


def cmd_run(sweep, args):
    if args.index is not None:
        run = runs(sweep)[args.index]
    elif args.variant:
        if args.variant not in sweep['variants']:
            sys.exit(f"Unknown variant {args.variant!r}; see python rl/sweep.py list")
        lams = sweep['variants'][args.variant]['lambdas']
        run = (args.variant, sweep['seeds'][0] if args.seed is None else args.seed,
               lams[0] if args.lam is None else args.lam)
    else:
        sys.exit("run needs --index or --variant")
    variant, seed, lam = run
    out = run_dir(sweep, variant, seed)
    print(f"##### run {variant} seed {seed} λ {lam:g} -> {out}", flush=True)
    overrides, _ = run_overrides(sweep, *run, args.set)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f'sweep_run_{lambda_tag(lam)}.yaml'), 'w') as f:
        yaml.safe_dump({'variant': variant, 'seed': seed, 'sparsity_lambda': lam, 'overrides': overrides}, f,
                       sort_keys=False)
    run_predictor(sweep, run, args)   # skipped if this group's predictor is already trained
    run_stage(stage_cmd('train_agent.py', sweep, overrides, args), args.iterations)
    run_stage(stage_cmd('final_gnn.py', sweep, overrides, args), args.epochs)


def interp(keep, levels, values):
    """Linear interpolation of a top-K curve (levels ascending) at keep."""
    return float(np.interp(keep, levels, values)) if len(levels) else np.nan


def topk_curve(cfg, fc, test, seed):
    """Top-K GATv2 personal rows on the same split seed, sorted by keep (empty if the results file is missing)."""
    path = topk_results_path(cfg)
    if not path or not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if 'mask' in df:
        df = df[df['mask'] == 'personal']
    seed_col = 'split_seed' if 'split_seed' in df else 'seed'
    return df[(df['fc'] == fc) & (df['test'] == test) & (df[seed_col] == seed)].sort_values('keep_frac')


def topk_reference(curve, val_keep, test_keep):
    """Top-K val/test R² at the RL run's mean val/test keep (linear interpolation between keep levels: the 'same
    number of edges' comparison), at keep 100%, and at the keep level with the best val R²."""
    out = dict.fromkeys(['topk_val_r2_same_keep', 'topk_test_r2_same_keep', 'topk_full_test_r2',
                         'topk_bestval_keep', 'topk_bestval_test_r2'], np.nan)
    if curve.empty:
        return out
    best = curve.loc[curve['val_r2'].idxmax()]
    full = curve[np.isclose(curve['keep_frac'], 1.0)]
    out.update(topk_val_r2_same_keep=interp(val_keep, curve['keep_frac'], curve['val_r2']),
               topk_test_r2_same_keep=interp(test_keep, curve['keep_frac'], curve['test_r2']),
               topk_full_test_r2=full['test_r2'].iloc[0] if len(full) else np.nan,
               topk_bestval_keep=best['keep_frac'], topk_bestval_test_r2=best['test_r2'])
    return out


def keep_extremes(final_dir):
    """Fraction of test subjects whose agent kept 0% or 100% of the edges (aggregate of the per-subject masks)."""
    path = os.path.join(final_dir, 'stopped_masks_test.npy')
    if not os.path.exists(path):
        return {'test_frac_keep0': np.nan, 'test_frac_keep100': np.nan}
    keep = np.load(path).mean(1)
    return {'test_frac_keep0': float((keep == 0).mean()), 'test_frac_keep100': float((keep == 1).mean())}


SUMMARY_COLS = ['fc', 'test', 'group', 'variant', 'seed', 'sparsity_lambda', 'val_r2', 'test_r2', 'val_keep_frac_mean',
                'test_keep_frac_mean', 'test_keep_frac_sd', 'test_frac_keep0', 'test_frac_keep100',
                'topk_val_r2_same_keep', 'topk_test_r2_same_keep', 'val_r2_minus_topk_same_keep',
                'test_r2_minus_topk_same_keep', 'topk_full_test_r2', 'test_r2_minus_topk_full', 'topk_bestval_keep',
                'topk_bestval_test_r2', 'predictor_uses_fc', 'predictor_test_r2_full_graph',
                'predictor_test_r2_empty_graph', 'predictor_test_r2', 'predictor_test_r2_full', 'best_epoch',
                'pipeline_minutes_total']


def cmd_summary(sweep, args):
    rows = []
    for variant, seed, lam in runs(sweep):
        out_dir = run_dir(sweep, variant, seed)
        results = os.path.join(out_dir, 'results.csv')
        df = pd.read_csv(results) if os.path.exists(results) else pd.DataFrame()
        if 'sparsity_lambda' in df:
            df = df[np.isclose(df['sparsity_lambda'], lam)]
        if df.empty:
            print(f"  (no results yet: {variant} seed {seed} λ {lam:g})")
            continue
        overrides, pred_dir = run_overrides(sweep, variant, seed, lam, args.set)
        cfg = load_config(os.path.join(ROOT, sweep['config']), overrides)
        for _, r in df.drop_duplicates(['fc', 'test'], keep='last').iterrows():
            final_dir = os.path.join(out_dir, r['fc'], r['test'], lambda_tag(lam), 'final')
            row = {**r.to_dict(), 'variant': variant, 'group': sweep['variants'][variant]['group'] or 'base',
                   'seed': seed, 'sparsity_lambda': lam, **keep_extremes(final_dir),
                   **predictor_status(pred_dir, r['fc'], r['test']),
                   **topk_reference(topk_curve(cfg, r['fc'], r['test'], seed), r['val_keep_frac_mean'],
                                    r['test_keep_frac_mean'])}
            row['val_r2_minus_topk_same_keep'] = row['val_r2'] - row['topk_val_r2_same_keep']
            row['test_r2_minus_topk_same_keep'] = row['test_r2'] - row['topk_test_r2_same_keep']
            row['test_r2_minus_topk_full'] = row['test_r2'] - row['topk_full_test_r2']
            rows.append(row)
    if not rows:
        sys.exit(f"No finished runs under {sweep['root']}")
    table = pd.DataFrame(rows)
    table = table[[c for c in SUMMARY_COLS if c in table]].sort_values(
        ['fc', 'test', 'val_r2_minus_topk_same_keep'], ascending=[True, True, False])
    summary_dir = os.path.join(sweep['root'], 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    table.to_csv(os.path.join(summary_dir, 'sweep_summary.csv'), index=False)
    metrics = ['val_r2', 'test_r2', 'test_keep_frac_mean', 'val_r2_minus_topk_same_keep',
               'test_r2_minus_topk_same_keep']
    by_variant = table.groupby(['fc', 'test', 'group', 'variant', 'sparsity_lambda'])[metrics].agg(['mean', 'std', 'count'])
    by_variant.columns = ['_'.join(c) for c in by_variant.columns]
    by_variant = by_variant.reset_index().sort_values(['fc', 'test', 'val_r2_minus_topk_same_keep_mean'],
                                                      ascending=[True, True, False])
    by_variant.to_csv(os.path.join(summary_dir, 'sweep_summary_by_variant.csv'), index=False)
    with pd.option_context('display.width', 220, 'display.max_columns', 20):
        print(table[['test', 'variant', 'seed', 'sparsity_lambda', 'val_r2', 'test_r2', 'test_keep_frac_mean',
                     'test_frac_keep0', 'test_frac_keep100', 'val_r2_minus_topk_same_keep',
                     'test_r2_minus_topk_same_keep']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    if 'predictor_uses_fc' in table and (table['predictor_uses_fc'] == False).any():   # noqa: E712 (None = unknown)
        bad = sorted(table.loc[table['predictor_uses_fc'] == False, 'variant'].unique())   # noqa: E712
        print(f"\nWARNING: the shared reward predictor of {bad} barely uses FC (predictor_uses_fc = False): those runs "
              f"got no edge signal and are invalid.")
    print(f"\nWrote {summary_dir}/sweep_summary.csv (sorted by val R² minus top-K at the same keep) and "
          f"sweep_summary_by_variant.csv")
    # Aggregate-only copy into the repo (CLAUDE.md): only {root}/summary/*.csv|png, checked by the ID guard
    base = load_config(os.path.join(ROOT, sweep['config']), [*sweep.get('common', []), *args.set])
    auto_export({'paths': {'output_dir': sweep['root'], 'export_dir': base['paths'].get('export_dir')}})


def main():
    parser = argparse.ArgumentParser(description="RL variant sweep", formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__)
    parser.add_argument('command', choices=('list', 'predictors', 'run', 'summary'))
    parser.add_argument('--variants', default='configs/rl_variants.yaml')
    parser.add_argument('--index', type=int, help='run: index from `list`; predictors: predictor group index')
    parser.add_argument('--variant', help='run: variant name (with --seed / --lam; default the first of each)')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--lam', type=float)
    parser.add_argument('--tests', nargs='+')
    parser.add_argument('--fc', nargs='+')
    parser.add_argument('--max-subjects', type=int)
    parser.add_argument('--root', help='Override the root output folder of the variants file')
    parser.add_argument('--max-epochs', type=int, help='Smoke tests: passed to the predictor and final GNN stages')
    parser.add_argument('--iterations', type=int, help='Smoke tests: passed to the agent stage')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='Overrides added to every run')
    parser.add_argument('--groups', nargs='+', help='Only these groups (overrides the groups: switches)')
    parser.add_argument('--only', nargs='+', help='Only these variants (plus base)')
    parser.add_argument('--lambdas', nargs='+', type=float, help='Replace the default λ grid (not per-variant lambdas)')
    args = parser.parse_args()
    sweep = load_sweep(args.variants if os.path.isabs(args.variants) else os.path.join(ROOT, args.variants),
                       args.groups, args.only, args.lambdas)
    if args.root:
        sweep['root'] = args.root
    args.epochs = ['--max-epochs', str(args.max_epochs)] if args.max_epochs else []
    args.iterations = ['--iterations', str(args.iterations)] if args.iterations else []
    {'list': cmd_list, 'predictors': cmd_predictors, 'run': cmd_run, 'summary': cmd_summary}[args.command](sweep, args)


if __name__ == '__main__':
    main()
