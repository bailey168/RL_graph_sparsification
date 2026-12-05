"""No participant information in the repo (CLAUDE.md): code_outputs/ holds aggregate results only, and the exporter
(common/export_results.py) refuses anything that looks like participant data."""
import os
import re
import subprocess

import pandas as pd
import pytest

from common.export_results import ParticipantDataError, check_table, export_results

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_OUTPUTS = os.path.join(ROOT, 'code_outputs')
EID_LIKE = re.compile(rb'(?<![\d.])[1-9]\d{6}(?![\d.])')   # a bare 7-digit integer (UK Biobank EID format)
PARTICIPANT_FILE = re.compile(r'(eid|split|prediction)|\.(npy|npz|pkl|pt|db)$', re.IGNORECASE)


def repo_result_files():
    out = []
    for dirpath, _, files in os.walk(CODE_OUTPUTS):
        out += [os.path.join(dirpath, f) for f in files]
    return out


def test_code_outputs_has_no_participant_files():
    bad = [os.path.relpath(p, ROOT) for p in repo_result_files() if PARTICIPANT_FILE.search(os.path.basename(p))]
    assert not bad, bad


@pytest.mark.parametrize('path', [p for p in repo_result_files() if p.endswith('.csv')],
                         ids=lambda p: os.path.relpath(p, CODE_OUTPUTS))
def test_code_outputs_csvs_have_no_ids(path):
    check_table(pd.read_csv(path), os.path.relpath(path, ROOT))
    with open(path, 'rb') as f:
        assert not EID_LIKE.search(f.read()), f"{path}: contains a 7-digit EID-like integer"


def test_gitignore_blocks_participant_files():
    probes = ['out/eids_test.npy', 'out/splits/GF_test_eids.txt', 'out/test_predictions.csv', 'out/model.pt',
              'out/preprocessors.pkl', 'out/study.db']
    proc = subprocess.run(['git', 'check-ignore', '--no-index', *probes], capture_output=True, text=True, cwd=ROOT)
    assert sorted(proc.stdout.split()) == sorted(probes), proc.stdout + proc.stderr


@pytest.mark.parametrize('df', [
    pd.DataFrame({'eid': [1, 2]}),
    pd.DataFrame({'subject_id': [1, 2]}),
    pd.DataFrame({'Participant ID': ['a', 'b']}),
    pd.DataFrame({'actual': [1.0], 'predicted': [2.0]}),
    pd.DataFrame({'x': [1234567, 6543210]}),
])
def test_check_table_rejects_participant_data(df):
    with pytest.raises(ParticipantDataError):
        check_table(df, 'probe.csv')


def test_check_table_accepts_aggregates():
    check_table(pd.DataFrame({'keep_frac': [0.2, 1.0], 'n': [12, 9792], 'r2': [0.05, 0.09], 'n_train': [45705] * 2,
                              'seed': [0, 1], 'edge': [3, 4]}), 'probe.csv')


def test_export_whitelist_and_abort(tmp_path):
    out = tmp_path / 'run'
    (out / 'summary').mkdir(parents=True)
    (out / 'FC55' / 'GF' / 'final').mkdir(parents=True)
    pd.DataFrame({'fc': ['FC55'], 'test_r2': [0.09], 'n_test': [9794]}).to_csv(out / 'results.csv', index=False)
    pd.DataFrame({'keep_frac': [0.0, 1.0], 'n': [2, 9792], 'r2': [-1.0, 0.09]}).to_csv(
        out / 'summary' / 'r2_by_keep.csv', index=False)
    (out / 'summary' / 'plot.png').write_bytes(b'png')
    pd.DataFrame({'eid': [1234567], 'predicted': [0.1]}).to_csv(out / 'FC55' / 'GF' / 'final' / 'test_predictions.csv')
    (out / 'FC55' / 'GF' / 'final' / 'eids_test.npy').write_bytes(b'x')

    written = export_results(str(out), str(tmp_path / 'dest'))
    assert sorted(written) == ['results.csv', 'summary/plot.png', 'summary/r2_by_keep.csv']
    files = sorted(str(p.relative_to(tmp_path / 'dest')) for p in (tmp_path / 'dest').rglob('*') if p.is_file())
    assert files == sorted(written)
    # Copied unchanged: low participant counts in aggregate tables are allowed (no IDs, no participant information)
    assert pd.read_csv(tmp_path / 'dest' / 'summary' / 'r2_by_keep.csv')['n'].tolist() == [2, 9792]

    # One bad whitelisted file aborts the whole export: nothing is written
    pd.DataFrame({'eid': [1234567], 'keep_frac': [1.0]}).to_csv(out / 'summary' / 'per_subject.csv', index=False)
    with pytest.raises(ParticipantDataError):
        export_results(str(out), str(tmp_path / 'dest2'))
    assert not (tmp_path / 'dest2').exists()
