import pytest

pytest.importorskip("torch")
from cgtrain.choose import choose  # noqa: E402


def test_the_lowest_mean_wins_then_its_best_seed():
    assert choose({"core": {0: 0.9, 1: 0.7}, "core_cuad": {0: 0.6, 1: 0.65}}) == ("core_cuad", 0)


def test_the_unclear_licence_needs_a_clear_win():
    close = {"core_cuad": {0: 0.60, 1: 0.70}, "core_ledgar": {0: 0.58, 1: 0.69}}
    clear = {"core_cuad": {0: 0.60, 1: 0.61}, "core_ledgar": {0: 0.40, 1: 0.41}}
    assert choose(close)[0] == "core_cuad"
    assert choose(clear)[0] == "core_ledgar"
