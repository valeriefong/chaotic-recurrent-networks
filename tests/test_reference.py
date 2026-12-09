"""Weights and spectra equal those of the code that produced the paper's results.

Reference: tests/data/reference.npz.
"""
from pathlib import Path
import numpy as np
import pytest
import torch
from rnn_lyapunov import ADL, DC, Random, spectrum
from rnn_lyapunov.models import dc_random_selection_W, dc_zeroed_diagonal_W

REF = np.load(Path(__file__).parent / 'data' / 'reference.npz')
pytestmark = pytest.mark.skipif(str(REF['torch_version']) != torch.__version__,
                                reason=f"reference made with torch {REF['torch_version']}")
MODELS = {'random': Random, 'dc': DC, 'adl': ADL}
WEIGHTS = {
    'random': lambda: Random(50, 3, 0).W,
    'dc': lambda: DC(50, 3, 0).W,
    'adl_g1': lambda: ADL(50, 1, 0).W,
    'adl_g10': lambda: ADL(50, 10, 0).W,
    'dc_random_selection': lambda: 3 * torch.tensor(dc_random_selection_W(50, 0),
                                                    dtype=torch.float32),
    'dc_zeroed_diagonal': lambda: 3 * torch.tensor(dc_zeroed_diagonal_W(50, 0),
                                                   dtype=torch.float32),
}


@pytest.mark.parametrize('case', WEIGHTS)
def test_weights_match_reference(case):
    assert np.array_equal(WEIGHTS[case]().numpy(), REF[case + '_W'])


@pytest.mark.parametrize('case', ['random_g3', 'dc_g3', 'adl_g10', 'random_g100'])
def test_spectrum_matches_reference(case):
    torch.set_num_threads(1)
    N, g, dt, T_ONS = REF[case + '_settings']
    model = MODELS[case.split('_')[0]](int(N), g, 0)
    lam = spectrum(model, dt, T_ONS, T_transient=20, T_warmup=10, T_sim=50)
    assert np.array_equal(lam, np.sort(REF[case + '_exponents'])[::-1])
