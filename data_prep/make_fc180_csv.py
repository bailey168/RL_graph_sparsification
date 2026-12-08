"""Build combined_data_{TEST}_no_outliers.csv with FC180 (Glasser HCP-MMP1.0, left+right merged, 180 regions).

Source: per-subject seed-based connectivity files {eid}.txt (FSL dual regression, one row per seed region), from
"Opposing brain signatures of sleep in task-based and resting-state conditions" (doi 10.1038/s41467-023-43737-7).

Every column of the existing FC21/FC55 CSV (eid, demographics, targets, FC25/FC100 edges) is kept, in its row
order, for the subjects that also have a valid seed-based matrix, and these columns are appended:
  FC180 (A-B)            16,110 undirected edges, upper triangle in Glasser order (parse_region_map format)
  FC180_seed_mean (A)    mean of seed A's raw off-diagonal row     (removed by row z-scoring)
  FC180_seed_sd (A)      SD of seed A's raw off-diagonal row       (removed by row z-scoring)
  FC180_global_mean      mean of all raw off-diagonal values (brain-wide mean connectivity)

File format (checked on samples of the files): rows are labelled ("V1_ROI ...") and in a varying order; columns are
in Glasser order in every file; some files repeat rows as identical copies (the first copy is kept); a few have an
empty or NaN seed row (the file is dropped).

Edge values (--edge-value):
  rowz (default): z-score each row over its 179 off-diagonal entries (removes each seed's offset and scale), then
                  average the two directions, (Z + Z^T) / 2.
  raw:            average the raw directions, (M + M^T) / 2.

Prints aggregate counts only (no EIDs). Run on the cluster, e.g.
  python -u data_prep/make_fc180_csv.py --test GF --limit 200 --workers 4    # smoke test (writes *_limit200.csv)
  python -u data_prep/make_fc180_csv.py --test GF --workers 8                # full run (~5 GB CSV)
"""
import argparse
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

SBC_DIR = '/external/rprshnas01/netdata_kcni/dflab/team/ma/ukb/imaging/seed_based_correlation'
OLD_DIR = '/external/rprshnas01/tigrlab/scratch/bng/cartbind/data/UKB_new_data/combined_data_no_outliers'
OUT_ROOT = '/external/rprshnas01/tigrlab/scratch/bng/cartbind/data/UKB_new_data'
TARGETS = {'GF': 'p20016_i2', 'PAL': 'p20197_i2', 'DSST': 'p23324_i2', 'TMT': 'p6350_i2'}

# Column order of every file = Glasser HCP-MMP1.0 index order (recovered from the data: each seed's strongest
# column is its own region in 99% of rows of the group mean). Names as in the files, without the "_ROI" suffix.
NAMES = """V1 MST V6 V2 V3 V4 V8 4 3b FEF PEF 55b V3A RSC POS2 V7 IPS1 FFC V3B LO1 LO2 PIT MT A1 PSL SFL PCV STV
7Pm 7m POS1 23d v23ab d23ab 31pv 5m 5mv 23c 5L 24dd 24dv 7AL SCEF 6ma 7Am 7PL 7PC LIPv VIP MIP 1 2 3a 6d 6mp 6v
p24pr 33pr a24pr p32pr a24 d32 8BM p32 10r 47m 8Av 8Ad 9m 8BL 9p 10d 8C 44 45 47l a47r 6r IFJa IFJp IFSp IFSa
p9_46v 46 a9_46v 9_46d 9a 10v a10p 10pp 11l 13l OFC 47s LIPd 6a i6_8 s6_8 43 OP4 OP1 OP2_3 52 RI PFcm PoI2 TA2
FOP4 MI Pir AVI AAIC FOP1 FOP3 FOP2 PFt AIP EC PreS H ProS PeEc STGa PBelt A5 PHA1 PHA3 STSda STSdp STSvp TGd
TE1a TE1p TE2a TF TE2p PHT PH TPOJ1 TPOJ2 TPOJ3 DVT PGp IP2 IP1 IP0 PFop PF PFm PGi PGs V6A VMV1 VMV3 PHA2 V4t
FST V3CD LO3 VMV2 31pd 31a VVC 25 s32 pOFC PoI1 Ig FOP5 p10p p47r TGv MBelt LBelt A4 STSva TE1m PI a32pr
p24""".split()
N = 180
assert len(NAMES) == N and len(set(NAMES)) == N and not any('-' in n for n in NAMES)
LABELS = [n + '_ROI' for n in NAMES]          # row labels as written in the files
LABEL_SET = set(LABELS)
IU = np.triu_indices(N, 1)
OFF = ~np.eye(N, dtype=bool)
EDGE_COLS = [f'FC180 ({NAMES[i]}-{NAMES[j]})' for i, j in zip(*IU)]
NEW_COLS = (EDGE_COLS + [f'FC180_seed_mean ({n})' for n in NAMES]
            + [f'FC180_seed_sd ({n})' for n in NAMES] + ['FC180_global_mean'])
EDGE_VALUES = ('rowz', 'raw')


def parse_sbc_file(path, edge_value='rowz'):
    """Read one subject's seed-based file.

    Returns (status, vec, diag_frac). status starts with 'ok' when the file is usable; vec (float32, len(NEW_COLS))
    holds the undirected edges, seed means, seed SDs and global mean; diag_frac is the fraction of seeds whose
    strongest column is their own region (QC for the column order). vec and diag_frac are None when not usable.
    """
    if edge_value not in EDGE_VALUES:
        raise ValueError(f'edge_value must be one of {EDGE_VALUES}, got {edge_value!r}')
    rows, n_lines = {}, 0
    try:
        with open(path) as fh:
            for line in fh:
                t = line.split()
                if not t:
                    continue
                n_lines += 1
                if t[0] not in rows:                      # repeats are identical copies: keep the first
                    rows[t[0]] = t[1:]
    except OSError:
        return 'read_error', None, None
    if set(rows) != LABEL_SET:
        return 'wrong_labels', None, None
    if any(len(v) != N for v in rows.values()):
        return 'empty_or_short_row', None, None
    try:
        M = np.array([rows[l] for l in LABELS], dtype=np.float64)   # rows into the (Glasser) column order
    except ValueError:
        return 'non_numeric', None, None
    if not np.isfinite(M).all():
        return 'nan', None, None

    Moff = np.where(OFF, M, np.nan)
    mu, sd = np.nanmean(Moff, 1), np.nanstd(Moff, 1)
    if not (sd > 0).all():
        return 'zero_sd_row', None, None
    A = (M - mu[:, None]) / sd[:, None] if edge_value == 'rowz' else M
    S = (A + A.T) / 2                                       # undirected: average of i->j and j->i
    vec = np.concatenate([S[IU], mu, sd, [M[OFF].mean()]]).astype(np.float32)
    diag_frac = float(np.mean(M.argmax(1) == np.arange(N)))
    return ('ok_deduplicated' if n_lines > N else 'ok'), vec, diag_frac


def _job(args):
    eid, path, edge_value = args
    return (eid,) + parse_sbc_file(path, edge_value)


def output_path(out_root, test, edge_value, limit=None):
    out_dir = os.path.join(out_root, f'combined_data_FC180_{edge_value}_no_outliers')
    name = f'combined_data_{test}_no_outliers' + (f'_limit{limit}' if limit else '') + '.csv'
    return os.path.join(out_dir, name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--test', default='GF', choices=list(TARGETS))
    ap.add_argument('--edge-value', default='rowz', choices=list(EDGE_VALUES))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None, help='first N subjects only (smoke test, writes *_limitN.csv)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--sbc-dir', default=SBC_DIR, help='folder of per-subject {eid}.txt seed-based files')
    ap.add_argument('--old-dir', default=OLD_DIR, help='folder of the FC21/FC55 combined_data_{TEST}_no_outliers.csv')
    ap.add_argument('--out-root', default=OUT_ROOT, help='the CSV goes to {out-root}/combined_data_FC180_{edge}_no_outliers/')
    ap.add_argument('--chunk-rows', type=int, default=1000, help='rows written per CSV chunk')
    a = ap.parse_args(argv)

    out_path = output_path(a.out_root, a.test, a.edge_value, a.limit)
    old_path = os.path.join(a.old_dir, f'combined_data_{a.test}_no_outliers.csv')
    if os.path.abspath(out_path) == os.path.abspath(old_path):
        sys.exit('refusing to write over the FC21/FC55 CSV')
    if os.path.exists(out_path) and not a.overwrite:
        sys.exit(f'{out_path} exists (pass --overwrite)')

    t0 = time.time()
    old = pd.read_csv(old_path)
    target = TARGETS[a.test]
    if 'eid' not in old.columns or target not in old.columns:
        sys.exit(f'{old_path}: missing the eid or {target} column')
    old['eid'] = old['eid'].astype(np.int64)
    if not old['eid'].is_unique:
        sys.exit(f'{old_path}: duplicate eids')
    if any(c in old.columns for c in NEW_COLS):
        sys.exit(f'{old_path}: already has FC180 columns')

    files = {int(f[:-4]) for f in os.listdir(a.sbc_dir) if f.endswith('.txt') and f[:-4].isdigit()}
    eids = [e for e in old['eid'].tolist() if e in files]
    print(f'[{a.test}] old CSV: {len(old)} rows x {old.shape[1]} cols; with an FC180 file: {len(eids)}; '
          f'FC180 files without a {a.test} row: {len(files) - len(eids)}  ({time.time() - t0:.0f} s)', flush=True)
    if a.limit:
        eids = eids[:a.limit]

    jobs = [(e, os.path.join(a.sbc_dir, f'{e}.txt'), a.edge_value) for e in eids]
    status, vecs, diag = Counter(), {}, []

    def collect(results):
        for k, (eid, st, vec, dfrac) in enumerate(results, 1):
            status[st] += 1
            if vec is not None:
                vecs[eid] = vec
                diag.append(dfrac)
            if k % 2000 == 0:
                print(f'  {k}/{len(jobs)} files read ({time.time() - t0:.0f} s)', flush=True)

    if a.workers > 1:
        with Pool(a.workers) as pool:
            collect(pool.imap(_job, jobs, chunksize=32))
    else:
        collect(map(_job, jobs))

    print('file status:', dict(status.most_common()), flush=True)
    if not vecs:
        sys.exit('no usable FC180 files')
    diag = np.array(diag)
    print(f'QC, fraction of seeds whose strongest column is their own region: p1 {np.percentile(diag, 1):.3f}, '
          f'p5 {np.percentile(diag, 5):.3f}, median {np.median(diag):.3f}; subjects below 0.3: {(diag < 0.3).sum()}',
          flush=True)

    kept = [e for e in eids if e in vecs]                   # old CSV row order
    base = old.set_index('eid').loc[kept]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + '.tmp'
    for start in range(0, len(kept), a.chunk_rows):
        ids = kept[start:start + a.chunk_rows]
        block = np.round(np.stack([vecs.pop(e) for e in ids]).astype(np.float64), 6)
        chunk = pd.concat([base.loc[ids].reset_index(), pd.DataFrame(block, columns=NEW_COLS)], axis=1)
        chunk.to_csv(tmp, mode='w' if start == 0 else 'a', header=start == 0, index=False)
    os.replace(tmp, out_path)

    ncols = pd.read_csv(out_path, nrows=1).shape[1]
    print(f'wrote {len(kept)} rows x {ncols} cols ({len(EDGE_COLS)} FC180 edges) -> {out_path} '
          f'({os.path.getsize(out_path) / 1e9:.2f} GB, {time.time() - t0:.0f} s total)')
    return out_path


if __name__ == '__main__':
    main()
