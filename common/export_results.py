"""Aggregate-only copy of a results folder into the repo's code_outputs/ (never participant data).

Participant information and participant IDs never go into the git repo (see CLAUDE.md). This module is the only way
results get there:
  - Whitelist: {output_dir}/results.csv and best_params.csv (one row per run / study), and {output_dir}/summary/*.csv
    and *.png. Nothing else is copied: no EIDs, splits, per-subject predictions/masks/stop steps, preprocessors,
    model weights or study databases.
  - Guard, on every CSV before anything is copied: no ID-like column names (eid, id, participant, subject, ...), no
    per-subject prediction columns (actual, predicted, y_true, y_pred), and no column of 7-digit EID-like integers.
    Any hit aborts the whole export (nothing is written).
  - Files are copied unchanged. Low participant counts in aggregate tables (e.g. an r2_by_keep group with n = 2) are
    allowed: they carry no participant information or IDs (user decision, 2026-12-05).
Destination: {paths.export_dir}/{basename(paths.output_dir)}/, same layout. paths.export_dir is relative to the repo
root (configs/topk.yaml sets code_outputs); null or missing turns the export off.

Example:
    python common/export_results.py --config configs/rl.yaml
"""
import argparse
import glob
import os
import re
import shutil
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP_LEVEL_FILES = ('results.csv', 'best_params.csv')
SUMMARY_PATTERNS = ('*.csv', '*.png')
ID_TOKENS = {'eid', 'eids', 'id', 'ids', 'participant', 'participants', 'subject', 'subjects', 'subj'}
PREDICTION_COLUMNS = {'actual', 'predicted', 'y_true', 'y_pred', 'prediction', 'predictions'}
EID_RANGE = (1_000_000, 9_999_999)   # UK Biobank EIDs are 7-digit integers


class ParticipantDataError(ValueError):
    """A file looks like it holds participant information; the export is aborted."""


def export_files(output_dir):
    """(source path, path relative to output_dir) of every whitelisted file that exists."""
    files = [(os.path.join(output_dir, f), f) for f in TOP_LEVEL_FILES if os.path.isfile(os.path.join(output_dir, f))]
    for pattern in SUMMARY_PATTERNS:
        for path in sorted(glob.glob(os.path.join(output_dir, 'summary', pattern))):
            files.append((path, os.path.relpath(path, output_dir)))
    return files


def check_table(df, name):
    """Raise ParticipantDataError if the table has ID-like or per-subject prediction columns, or EID-like values."""
    for col in map(str, df.columns):
        tokens = set(re.split(r'[^a-z0-9]+', col.lower()))
        if tokens & ID_TOKENS:
            raise ParticipantDataError(f"{name}: ID-like column {col!r}")
        if col.lower() in PREDICTION_COLUMNS:
            raise ParticipantDataError(f"{name}: per-subject prediction column {col!r}")
    for col in df.columns:
        values = pd.to_numeric(df[col], errors='coerce').dropna()
        if len(values) and (values == np.round(values)).all() and values.between(*EID_RANGE).all():
            raise ParticipantDataError(f"{name}: column {col!r} holds 7-digit EID-like integers")


def export_dest(cfg):
    """{repo}/{paths.export_dir}/{basename(output_dir)}, or None when paths.export_dir is unset/null."""
    export_dir = cfg['paths'].get('export_dir')
    if not export_dir:
        return None
    root = export_dir if os.path.isabs(export_dir) else os.path.join(REPO_ROOT, export_dir)
    return os.path.join(root, os.path.basename(os.path.normpath(cfg['paths']['output_dir'])))


def export_results(output_dir, dest):
    """Check every whitelisted file, then copy them to dest unchanged. Returns the relative paths written."""
    files = export_files(output_dir)
    for src, rel in files:
        if rel.endswith('.csv'):
            check_table(pd.read_csv(src), rel)
    for src, rel in files:   # only after every file passed the checks
        out = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(src, out)
    return [rel for _, rel in files]


def auto_export(cfg):
    """Export at the end of a summary; never raises (a failed export must not lose training results)."""
    dest = export_dest(cfg)
    if dest is None:
        return None
    try:
        written = export_results(cfg['paths']['output_dir'], dest)
        print(f"Exported {len(written)} aggregate file(s) to {dest}")
        return dest
    except ParticipantDataError as e:
        print(f"EXPORT ABORTED, nothing copied: {e}")
    except Exception:   # noqa: BLE001
        traceback.print_exc()
        print("Export failed; rerun python common/export_results.py by hand")
    return None


def main():
    parser = argparse.ArgumentParser(description="Copy aggregate results (no participant data) into the repo")
    parser.add_argument('--config', required=True)
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='Config overrides')
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    dest = export_dest(cfg)
    if dest is None:
        sys.exit("paths.export_dir is not set; nothing to do")
    written = export_results(cfg['paths']['output_dir'], dest)
    print(f"Exported {len(written)} aggregate file(s) to {dest}")


if __name__ == '__main__':
    main()
