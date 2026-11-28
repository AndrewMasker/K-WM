import pytest
import torch

from kwm.losses import LossSet, LossSetConfig

B, T, NS, G, C = 2, 3, 4, 2, 8


def _records():
    pi = torch.softmax(torch.randn(B, T, NS, G, C), -1)
    return {
        "decoded": torch.randn(B, T, 5, 6, requires_grad=True),
        "target": torch.randn(B, T, 5, 6),
        "pi": pi.requires_grad_(),
        "pi_hat": torch.softmax(torch.randn(B, T, NS, G, C), -1).requires_grad_(),
        "z": torch.randn(B, T, 7, 6),
        "k": torch.randn(B, T, 7, 6),
        "proprio_pred": torch.randn(B, T, 2),
        "proprio_target": torch.randn(B, T, 2),
    }


def _set(**terms):
    return LossSet(LossSetConfig(terms=terms))


def test_weighted_total():
    r = _records()
    ls = _set(rec={"name": "rec", "weight": 2.0}, dyn={"name": "kl_dyn", "weight": 0.5})
    out = ls(r)
    torch.testing.assert_close(out.total, 2.0 * out.terms["rec"] + 0.5 * out.terms["dyn"])


def test_zero_weight_skipped():
    out = _set(rec={"name": "rec"}, roll={"name": "roll", "weight": 0.0})(_records())
    assert "roll" not in out.terms


def test_roll_raises_until_written():
    with pytest.raises(NotImplementedError):
        _set(roll={"name": "roll", "weight": 0.1})(_records())


def test_free_bits_floor_per_slot():
    r = _records()
    r["pi_hat"] = r["pi"].detach().clone()
    out = _set(dyn={"name": "kl_dyn", "free_bits_per_slot": 0.0625})(r)
    torch.testing.assert_close(out.terms["dyn"], torch.tensor(0.0625 * NS))   # clipped at N_s * floor


def test_kl_stop_gradients_on_opposite_sides():
    r = _records()
    _set(dyn={"name": "kl_dyn", "free_bits_per_slot": 0.0})(r).total.backward()
    assert r["pi"].grad is None and r["pi_hat"].grad is not None
    r = _records()
    _set(rep={"name": "kl_rep", "free_bits_per_slot": 0.0})(r).total.backward()
    assert r["pi"].grad is not None and r["pi_hat"].grad is None


def test_missing_records_fail_clearly():
    r = _records()
    del r["proprio_target"]
    with pytest.raises(KeyError, match="proprio_target"):
        _set(prop={"name": "prop"})(r)


def test_var_floor_penalizes_constant_tokens():
    r = _records()
    r["k"] = torch.zeros_like(r["k"])
    r["z"] = torch.zeros_like(r["z"])
    out = _set(var={"name": "var", "threshold": 0.1})(r)
    torch.testing.assert_close(out.terms["var"], torch.tensor(0.2))
