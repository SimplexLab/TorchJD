from math import nextafter
from typing import Literal

import torch
from pytest import mark, raises
from torch import Tensor
from torch.optim import SGD
from torch.testing import assert_close
from utils.tensors import eye_, tensor_, zeros_

from torchjd.aggregation import EntropicLMOMGDA
from torchjd.autojac import backward, jac_to_grad

from ._asserts import assert_expected_structure
from ._inputs import scaled_matrices, typical_matrices


@mark.parametrize("matrix", typical_matrices + scaled_matrices)
@mark.parametrize("norm", ["l2", "linf"])
def test_expected_structure(matrix: Tensor, norm: Literal["l2", "linf"]) -> None:
    assert_expected_structure(EntropicLMOMGDA(norm=norm), matrix)


def test_representations() -> None:
    aggregator = EntropicLMOMGDA(norm="l2")
    assert (
        repr(aggregator) == "EntropicLMOMGDA(norm='l2', eta=0.0001, radius=1.0, tau=0.0, kappa=0.0)"
    )
    assert str(aggregator) == "EntropicLMOMGDA(l2)"
    assert str(EntropicLMOMGDA(norm="linf")) == "EntropicLMOMGDA(linf)"


@mark.parametrize(
    ("name", "valid", "invalid"),
    [
        ("eta", 0.1, 0.0),
        ("eta", 0.1, float("nan")),
        ("radius", 2.0, float("inf")),
        ("radius", 2.0, -1.0),
        ("tau", 0.5, -1.0),
        ("kappa", 0.2, 1.1),
        ("norm", "linf", "spectral"),
    ],
)
def test_hyperparameter_validation(name: str, valid: float | str, invalid: float | str) -> None:
    aggregator = EntropicLMOMGDA(norm="l2")
    setattr(aggregator, name, valid)
    with raises(ValueError, match=name):
        setattr(aggregator, name, invalid)
    assert getattr(aggregator, name) == valid


def test_infeasible_floor_and_empty_objectives() -> None:
    aggregator = EntropicLMOMGDA(norm="l2", kappa=0.4)
    with raises(ValueError, match="kappa"):
        aggregator(eye_(3))
    with raises(ValueError, match="at least one objective"):
        aggregator(zeros_(0, 3))


@mark.parametrize("tau", [0.0, 0.6])
def test_l2_update_recurrence(tau: float) -> None:
    eta, radius = 0.7, 2.0
    aggregator = EntropicLMOMGDA(norm="l2", eta=eta, radius=radius, tau=tau)
    weights = tensor_([0.5, 0.5])
    matrices = [tensor_([[3.0, -1.0], [-1.0, 2.0]]), eye_(2), eye_(2)]
    for matrix in matrices:
        blend = weights @ matrix
        direction = -radius * blend / blend.norm()
        assert_close(aggregator(matrix), -direction)
        proposal = weights * (eta * (matrix @ direction)).exp()
        proposal = proposal.pow(1.0 / (1.0 + eta * radius * tau))
        weights = proposal / proposal.sum()


def test_linf_uses_updated_weights_on_next_call() -> None:
    matrix = tensor_([[3.0, -1.0, 0.0], [-1.0, 2.0, 0.0]])
    aggregator = EntropicLMOMGDA(norm="linf", eta=1.0, radius=2.0)
    assert_close(aggregator(matrix), tensor_([2.0, 2.0, 0.0]))
    assert_close(aggregator(matrix), tensor_([-2.0, 2.0, 0.0]))


@mark.parametrize(
    ("proposal", "expected"),
    [
        ([0.7, 0.2, 0.1], [0.6, 0.2, 0.2]),  # Clipping the third also pushes the second below.
        ([0.6, 0.3, 0.1], [0.8 * 2 / 3, 0.8 / 3, 0.2]),
    ],
)
def test_clipping_redistributes_mass(proposal: list[float], expected: list[float]) -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0, kappa=0.2)
    matrix = -tensor_(proposal).log().unsqueeze(1)
    aggregator(matrix)
    direction = aggregator(eye_(3))
    assert_close(direction / direction.sum(), tensor_(expected))


@mark.parametrize("kappa", [1.0 / 3.0, nextafter(1.0 / 3.0, 0.0)])
def test_floor_at_or_near_uniform(kappa: float) -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0, kappa=kappa)
    aggregator(tensor_([[1.0], [100.0], [1000.0]]))
    direction = aggregator(eye_(3))
    assert_close(direction / direction.sum(), tensor_([1.0 / 3.0] * 3))


def test_weights_recover_after_softmax_underflow() -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0)
    aggregator(tensor_([[1000.0], [1.0]]))
    aggregator(tensor_([[1.0], [1000.0]]))
    assert_close(aggregator(eye_(2)), tensor_([0.5, 0.5]).sqrt())


def test_reset_restores_first_step_behavior() -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0)
    matrix = tensor_([[3.0, -1.0], [-1.0, 2.0]])
    first = aggregator(matrix)
    assert not torch.allclose(aggregator(matrix), first)
    aggregator.reset()
    assert_close(aggregator(matrix), first)


@mark.parametrize("initial_objectives", [None, 3])
def test_state_dict_restores_weights(initial_objectives: int | None) -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0)
    restored = EntropicLMOMGDA(norm="l2", eta=1.0)
    matrix = tensor_([[3.0, -1.0], [-1.0, 2.0]])
    first = aggregator(matrix)
    if initial_objectives is not None:
        restored(eye_(initial_objectives))
    restored.load_state_dict(aggregator.state_dict())

    next_direction = aggregator(matrix)
    assert not torch.allclose(next_direction, first)
    assert_close(restored(matrix), next_direction)


def test_loading_uninitialized_state_dict_resets_weights() -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0)
    matrix = tensor_([[3.0, -1.0], [-1.0, 2.0]])
    state = aggregator.state_dict()
    first = aggregator(matrix)
    assert not torch.allclose(aggregator(matrix), first)
    aggregator.load_state_dict(state)
    assert_close(aggregator(matrix), first)


def test_changing_objective_count_resets_weights() -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0)
    aggregator(tensor_([[100.0], [1.0]]))
    aggregator(eye_(3))
    assert_close(aggregator(eye_(2)), tensor_([0.5, 0.5]).sqrt())


def test_changing_input_dtype_resets_weights() -> None:
    aggregator = EntropicLMOMGDA(norm="l2", eta=1.0)
    aggregator(tensor_([[100.0], [1.0]], dtype=torch.float32))
    expected = tensor_([0.5, 0.5], dtype=torch.float64).sqrt()
    assert_close(aggregator(eye_(2, dtype=torch.float64)), expected)


@mark.parametrize("norm", ["l2", "linf"])
def test_zero_blend_is_zero_and_non_differentiable(norm: Literal["l2", "linf"]) -> None:
    matrix = tensor_([[1.0, -2.0], [-1.0, 2.0]], requires_grad=True)
    direction = EntropicLMOMGDA(norm=norm)(matrix)
    assert not direction.requires_grad
    assert_close(direction, zeros_(2))


@mark.parametrize("scale", [1e-30, 1e30])
def test_l2_normalizes_extreme_scales(scale: float) -> None:
    matrix = scale * tensor_([[3.0, 4.0]], dtype=torch.float32)
    assert_close(EntropicLMOMGDA(norm="l2")(matrix), tensor_([0.6, 0.8], dtype=torch.float32))


@mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_input_preserves_dtype(dtype: torch.dtype) -> None:
    matrix = tensor_([[3.0, 4.0]], dtype=dtype)
    assert_close(EntropicLMOMGDA(norm="l2")(matrix), tensor_([0.6, 0.8], dtype=dtype))


def test_jac_to_grad_and_optimizer_step() -> None:
    x = tensor_([0.0], requires_grad=True)
    y = tensor_([0.0], requires_grad=True)
    optimizer = SGD([x, y], lr=0.25)
    aggregator = EntropicLMOMGDA(norm="linf", eta=1.0, radius=2.0)
    for expected in [tensor_([2.0, 2.0]), tensor_([-2.0, 2.0])]:
        optimizer.zero_grad()
        backward([(3 * x - y).sum(), (-x + 2 * y).sum()])
        jac_to_grad([x, y], aggregator)
        assert x.grad is not None
        assert y.grad is not None
        assert_close(torch.cat([x.grad, y.grad]), expected)
        optimizer.step()

    assert_close(torch.cat([x, y]), tensor_([0.0, -1.0]))
