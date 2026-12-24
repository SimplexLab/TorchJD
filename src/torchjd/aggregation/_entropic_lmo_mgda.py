from math import isfinite, log
from typing import Any, Literal

import torch
from torch import Tensor

from torchjd._mixins import Stateful
from torchjd.linalg import Matrix

from ._aggregator_bases import Aggregator
from ._mixins import _NonDifferentiable


class EntropicLMOMGDA(Aggregator, Stateful, _NonDifferentiable):
    r"""
    :class:`~torchjd.Stateful` :class:`~torchjd.aggregation.Aggregator` implementing Algorithm 1
    of `Geometry-Aware Multi-Objective Optimization: Norm-Constrained Oracles with Entropic
    Weight Updates <https://arxiv.org/abs/2610.13773>`_.

    The linear minimization oracle acts on the flattened weighted sum of the Jacobian rows.
    The aggregation is the negative of the oracle direction :math:`D_t`, so an optimizer that
    subtracts the gradient takes a step along :math:`D_t`. Each call updates the task weights
    for the next call. Weights start uniformly and reset when the number of objectives, input
    dtype, or input device changes. Call :meth:`reset` when starting an independent run or
    changing the order of the objectives. Initialized task weights are included in the module
    state dict.

    :param norm: Norm defining the oracle ball, either ``"l2"`` or ``"linf"``.
    :param eta: Positive learning rate for the task-weight update.
    :param radius: Positive radius :math:`R` of the norm ball.
    :param tau: Non-negative entropy regularization coefficient.
    :param kappa: Task-weight floor in :math:`[0, 1/m]`, where :math:`m` is the number of
        objectives. Setting this attribute resets the weights.
    """

    def __init__(
        self,
        norm: Literal["l2", "linf"],
        eta: float = 1e-4,
        radius: float = 1.0,
        tau: float = 0.0,
        kappa: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("_log_weights", None)
        self._state_key: tuple[int, torch.dtype, torch.device] | None = None
        self.norm = norm
        self.eta = eta
        self.radius = radius
        self.tau = tau
        self.kappa = kappa

    @property
    def eta(self) -> float:
        return self._eta

    @eta.setter
    def eta(self, value: float) -> None:
        if not isfinite(value) or value <= 0.0:
            raise ValueError(f"Attribute `eta` must be finite and positive. Found eta={value!r}.")
        self._eta = value

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, value: float) -> None:
        if not isfinite(value) or value <= 0.0:
            raise ValueError(
                f"Attribute `radius` must be finite and positive. Found radius={value!r}."
            )
        self._radius = value

    @property
    def tau(self) -> float:
        return self._tau

    @tau.setter
    def tau(self, value: float) -> None:
        if not isfinite(value) or value < 0.0:
            raise ValueError(
                f"Attribute `tau` must be finite and non-negative. Found tau={value!r}."
            )
        self._tau = value

    @property
    def kappa(self) -> float:
        return self._kappa

    @kappa.setter
    def kappa(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Attribute `kappa` must be in [0, 1]. Found kappa={value!r}.")
        self._kappa = value
        self.reset()

    @property
    def norm(self) -> Literal["l2", "linf"]:
        return self._norm

    @norm.setter
    def norm(self, value: Literal["l2", "linf"]) -> None:
        if value not in ("l2", "linf"):
            raise ValueError(f'Attribute `norm` must be "l2" or "linf". Found norm={value!r}.')
        self._norm = value

    def reset(self) -> None:
        """Clears the stored task weights so the next forward starts from uniform."""
        self._log_weights = None
        self._state_key = None

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # PyTorch skips buffers registered as None. Allocate from the checkpoint before loading.
        saved_weights = state_dict.get(prefix + "_log_weights")
        if isinstance(saved_weights, Tensor):
            device = None if self._log_weights is None else self._log_weights.device
            self._log_weights = torch.empty_like(saved_weights, device=device)
        else:
            self._log_weights = None
        self._state_key = None
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, matrix: Matrix, /) -> Tensor:
        m = matrix.shape[0]
        if m == 0:
            raise ValueError("Parameter `matrix` must contain at least one objective.")
        if self.kappa > 1.0 / m:
            raise ValueError(
                f"Attribute `kappa` must be at most 1/{m}. Found kappa={self.kappa!r}."
            )

        # Use at least float32 for the gradient and weight calculations on low-precision inputs.
        dtype = torch.promote_types(matrix.dtype, torch.float32)
        jacobian = matrix.to(dtype=dtype)
        key = (m, matrix.dtype, matrix.device)
        log_weights = self._log_weights
        if log_weights is None or log_weights.shape != (m,) or self._state_key not in (None, key):
            log_weights = jacobian.new_full((m,), -log(m))
        else:
            log_weights = log_weights.to(jacobian)

        blend = log_weights.exp() @ jacobian
        if self.norm == "linf":
            blend = blend.sign()
        elif blend.numel() > 0:
            # Scale before taking the norm to avoid squaring very small or very large values.
            scale = blend.abs().amax()
            blend = blend / torch.where(scale == 0, 1.0, scale)
            norm = blend.norm()
            blend = blend / torch.where(norm == 0, 1.0, norm)
        aggregation = self.radius * blend

        if self.kappa < 1.0 / m:
            scores = -(jacobian @ aggregation)
            logits = (log_weights + self.eta * scores) / (1.0 + self.eta * self.radius * self.tau)
            log_weights = self._project_log_weights(logits)
        self._log_weights = log_weights
        self._state_key = key
        return aggregation.to(dtype=matrix.dtype)

    def _project_log_weights(self, logits: Tensor) -> Tensor:
        """Applies the KL projection in log space, keeping the free weights proportional."""
        if self.kappa == 0.0:
            return logits.log_softmax(dim=0)

        log_floor = log(self.kappa)
        free = torch.ones_like(logits, dtype=torch.bool)
        below_max = logits < logits.max()
        n_fixed = 0
        while True:
            free_logits = logits.masked_fill(~free, -torch.inf)
            free_mass = 1.0 - n_fixed * self.kappa
            log_weights = free_logits.log_softmax(dim=0) + log(free_mass)
            # A largest weight is at least 1/m and stays free even at the rounding boundary.
            newly_clipped = free & below_max & (log_weights < log_floor)
            n_clipped = int(newly_clipped.sum().item())
            if n_clipped == 0:
                return log_weights.clamp_min(log_floor)
            free = free & ~newly_clipped
            n_fixed += n_clipped

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(norm={self.norm!r}, eta={self.eta!r}, "
            f"radius={self.radius!r}, tau={self.tau!r}, kappa={self.kappa!r})"
        )

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.norm})"
