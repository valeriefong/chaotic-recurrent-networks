"""summary() on hand-computed spectra."""
import pytest
from rnn_lyapunov import summary


def test_chaotic_spectrum():
    s = summary([0.3, 0.1, -0.2, -0.5])
    assert s['lambda_1'] == 0.3 and s['n_pos'] == 2
    assert s['H'] == pytest.approx(0.4) and s['D'] == pytest.approx(3.4)


def test_stable_spectrum_has_zero_dimension():
    assert summary([-0.1, -1.0])['D'] == 0
