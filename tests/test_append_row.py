"""topk.run_sweep.append_row keeps results.csv aligned when rows gain or lack columns (e.g. 'attempts', added with the
collapse retry, appended to a results.csv written before it)."""
import pandas as pd

from topk.run_sweep import append_row


def test_append_row_aligns_columns(tmp_path):
    path = str(tmp_path / 'results.csv')
    append_row(path, {'keep_frac': 1.0, 'seed': 0, 'test_r2': 0.097})
    append_row(path, {'seed': 1, 'keep_frac': 0.8, 'test_r2': 0.09})                  # same columns, other order
    append_row(path, {'keep_frac': 1.0, 'seed': 4, 'test_r2': 0.098, 'attempts': 2})   # new column: file rewritten
    append_row(path, {'keep_frac': 0.2, 'seed': 2, 'test_r2': 0.07})                   # missing column: left empty
    df = pd.read_csv(path)
    assert df.columns.tolist() == ['keep_frac', 'seed', 'test_r2', 'attempts']
    assert df['seed'].tolist() == [0, 1, 4, 2]
    assert df['keep_frac'].tolist() == [1.0, 0.8, 1.0, 0.2]
    assert df['attempts'].isna().tolist() == [True, True, False, True] and df.loc[2, 'attempts'] == 2
