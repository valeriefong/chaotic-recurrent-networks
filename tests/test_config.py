"""Settings of Table S1."""
import csv
import os
import numpy as np
import pytest
from rnn_lyapunov import config


def test_grid():
    assert len(config.GAINS) == 59 and (config.GAINS[0], config.GAINS[-1]) == (0, 300)
    assert len(config.GAINS_ADL) == 55 and config.GAINS_ADL[-1] == 120
    assert config.SIZES == [20, 50, 100, 200, 500, 1000] and list(config.SEEDS) == list(range(20))


def test_dt_rule():
    assert config.dt_for(79.9) == 0.01 and config.dt_for(80) == 0.005


def test_silence_rule():
    chaotic, x = np.linspace(0.3, -2.0, 100), np.ones(100)
    assert config.is_silent(np.zeros(100), x)
    assert config.is_silent(chaotic, -np.ones(100))
    assert not config.is_silent(chaotic, x)


def test_run_point_random_is_not_silent():
    r = config.run_point('Random', 50, 3.0, 0)
    assert r['lambda_1'] > 0 and not r['silent'] and len(r['spectrum']) == 50


def test_grid_matches_supplementary_data1():
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'supplementary_data1_point_statistics.csv')
    if not os.path.exists(path):
        pytest.skip('data/ not present yet')
    with open(path) as f:
        rows = {(r['model'], int(r['N']), float(r['g'])) for r in csv.DictReader(f)}
    grid = {(m, N, g) for m in config.MODELS for N in config.SIZES
            for g in (config.GAINS_ADL if m == 'ADL' else config.GAINS)}
    grid |= {(m, 2000, g) for m, gs in config.GAINS_N2000.items() for g in gs}
    assert rows == grid
