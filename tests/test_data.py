"""Supplementary Data 1 and the small tables in data/."""
import glob
import os
import numpy as np
import pandas as pd
from rnn_lyapunov import config

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')


def supp():
    return pd.read_csv(os.path.join(DATA, 'supplementary_data1_point_statistics.csv'))


def test_supp_data1_rows():
    df = supp()
    assert set(df.model) == {'Random', 'DC', 'ADL'} and df.shape[1] == 49
    expected = sum(len(config.GAINS_ADL if m == 'ADL' else config.GAINS) * 6 + len(g)
                   for m, g in config.GAINS_N2000.items())
    assert len(df) == expected


def test_supp_data1_values():
    df = supp()
    num = df.select_dtypes('number')
    assert not np.isinf(num.values).any()
    stats = [c for c in df.columns if c not in ('model', 'N', 'g', 'averaged', 'n_networks', 'n_active', 'n_silent', 'n_chaotic', 'n_in_average')]
    assert not df.drop(columns=stats).isna().any().any()
    nan_rows = df[stats].isna().any(axis=1)
    assert not df.averaged[nan_rows].any() and (df.model[nan_rows] == 'ADL').all()
    assert (df.n_networks == 20).all() and (df.n_active + df.n_silent == df.n_networks).all()


def test_no_barcode_anywhere():
    for path in glob.glob(os.path.join(DATA, '*')):
        if path.endswith('.csv'):
            df = pd.read_csv(path)
            text = ' '.join(df.columns) + ' ' + ' '.join(df.select_dtypes('object').stack().astype(str))
        elif path.endswith('.npz'):
            with np.load(path, allow_pickle=True) as z:
                text = ' '.join(z.files) + ' ' + ' '.join(str(z[k]) for k in z.files if z[k].dtype.kind in 'USO')
        else:
            text = open(path).read()
        assert 'barcode' not in text.lower(), path
