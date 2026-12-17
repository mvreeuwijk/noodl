"""VQIP algebra and decision primitives as float64 tensors.

A VQIP is a tensor ``(..., 1 + K)``: column 0 is the volume, columns ``1..K`` the pollutants
in the order of `Pollutants`. Each operation transcribes WSIMOD 0.8.1's ``WSIObj``
(``wsimod/core/core.py``) in the same operation order, so results are bitwise equal.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from noodl._broadcast import broadcast_shapes

_ZERO_F64 = torch.tensor(0.0, dtype=torch.float64)
_ONE_F64 = torch.tensor(1.0, dtype=torch.float64)


def _f64(x) -> Tensor:
    """Coerce `x` to a float64 tensor (keeping an existing float64 tensor as-is)."""
    if isinstance(x, Tensor):
        return x if x.dtype == torch.float64 else x.to(torch.float64)
    if type(x) in (int, float, bool):
        if x == 0.0 and math.copysign(1.0, x) > 0.0:
            return _ZERO_F64
        if x == 1.0:
            return _ONE_F64
    return torch.as_tensor(x, dtype=torch.float64)


def _any_bool(mask) -> bool:
    """`bool(mask.any())` without launching a reduction kernel on 0-d scalar masks."""
    if not isinstance(mask, Tensor):
        return bool(mask)
    return bool(mask) if mask.ndim == 0 else bool(mask.any())


@dataclass(frozen=True)
class Pollutants:
    """The pollutant columns of a VQIP and which of them blend or add."""

    names: tuple[str, ...]
    additive: tuple[str, ...]
    non_additive: tuple[str, ...]
    K: int = field(init=False)
    additive_mask: Tensor = field(init=False, compare=False, repr=False)
    non_additive_mask: Tensor = field(init=False, compare=False, repr=False)
    volume_or_additive_mask: Tensor = field(init=False, compare=False, repr=False)
    non_additive_indices: tuple[int, ...] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        names = tuple(self.names)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "additive", tuple(self.additive))
        object.__setattr__(self, "non_additive", tuple(self.non_additive))
        if len(set(names)) != len(names):
            dup = next(n for n in names if names.count(n) > 1)
            raise ValueError(f"pollutant {dup!r} is listed twice in names")
        for name in self.additive + self.non_additive:
            if name not in names:
                raise ValueError(f"pollutant {name!r} is in an additive list but not in names")
        for name in names:
            a, n = name in self.additive, name in self.non_additive
            if a and n:
                raise ValueError(f"pollutant {name!r} is both additive and non-additive")
            if not a and not n:
                raise ValueError(f"pollutant {name!r} is neither additive nor non-additive")
        object.__setattr__(self, "K", len(names))
        add = torch.tensor([False] + [n in self.additive for n in names], dtype=torch.bool)
        non = torch.tensor([False] + [n in self.non_additive for n in names], dtype=torch.bool)
        object.__setattr__(self, "additive_mask", add)
        object.__setattr__(self, "non_additive_mask", non)
        object.__setattr__(
            self, "volume_or_additive_mask", add | torch.tensor([True] + [False] * len(names))
        )
        object.__setattr__(
            self,
            "non_additive_indices",
            tuple(1 + i for i, n in enumerate(names) if n in self.non_additive),
        )

    def column(self, name: str) -> int:
        """Column of pollutant ``name`` (1-based; column 0 is the volume)."""
        if name not in self.names:
            raise KeyError(f"unknown pollutant {name!r}")
        return self.names.index(name) + 1

    def to_vqip(self, values: Mapping[str, float], shape=()) -> Tensor:
        """A VQIP from ``{"volume": ..., name: ...}``; absent entries are 0."""
        unknown = set(values) - set(self.names) - {"volume"}
        if unknown:
            raise KeyError(f"unknown pollutant {sorted(unknown)[0]!r}")
        row = torch.zeros(1 + self.K, dtype=torch.float64)
        row[0] = values.get("volume", 0.0)
        for i, n in enumerate(self.names):
            row[1 + i] = values.get(n, 0.0)
        return row.expand(*tuple(shape), 1 + self.K).clone()

    def to_dict(self, vqip: Tensor) -> dict[str, float]:
        """One instance as ``{"volume": ..., name: ...}``."""
        out = {"volume": float(vqip[0])}
        for i, n in enumerate(self.names):
            out[n] = float(vqip[1 + i])
        return out


QUANTITY_ONLY = Pollutants((), (), ())


def empty(p: Pollutants, shape) -> Tensor:
    """All-zero VQIP of batch shape ``shape`` (core.py:34-45)."""
    return torch.zeros(*tuple(shape), 1 + p.K, dtype=torch.float64)


def safe_den(den: Tensor) -> Tensor:
    """``where(den != 0, den, 1)``: a denominator that never divides by zero."""
    return torch.where(den != 0, den, 1.0)


def _scalar(x: Tensor) -> float:
    return x.detach().item() if x.requires_grad else x.item()


def tmin(a: Tensor, b: Tensor) -> Tensor:
    """Python's ``min(a, b)``: ``a`` unless ``b < a``; detached comparison, gradient to the pick."""
    a, b = _f64(a), _f64(b)
    if a.ndim == 0 and b.ndim == 0:
        pick_b = _scalar(b) < _scalar(a)
        if not torch.is_grad_enabled() or not (a.requires_grad if pick_b else b.requires_grad):
            return b if pick_b else a
    return torch.where((b < a).detach(), b, a)


def tmax(a: Tensor, b: Tensor) -> Tensor:
    """Python's ``max(a, b)``: ``a`` unless ``b > a``; detached comparison, gradient to the pick."""
    a, b = _f64(a), _f64(b)
    if a.ndim == 0 and b.ndim == 0:
        pick_b = _scalar(b) > _scalar(a)
        if not torch.is_grad_enabled() or not (a.requires_grad if pick_b else b.requires_grad):
            return b if pick_b else a
    return torch.where((b > a).detach(), b, a)


def write(active: Tensor, new: Tensor, old: Tensor) -> Tensor:
    """``where(active, new, old)``; ``active`` ``(...)`` broadcasts over a VQIP's column axis.

    The column axis is added when either value has more dimensions than the mask, so an
    unbatched ``new`` written into a batched VQIP (or the reverse) is aligned by column, never
    by batch (a quantity-only VQIP has one column, which would otherwise broadcast against a
    batch of the same length)."""
    if not isinstance(new, Tensor):
        new = torch.as_tensor(new)
    if not isinstance(old, Tensor):
        old = torch.as_tensor(old)
    if (
        isinstance(active, Tensor)
        and active.ndim == 0
        and new.shape == old.shape
        and new.dtype == old.dtype
    ):
        take_new = bool(active)
        if not torch.is_grad_enabled() or not (
            old.requires_grad if take_new else new.requires_grad
        ):
            return new if take_new else old
    if max(new.ndim, old.ndim) > active.ndim:
        active = active[..., None]
    return torch.where(active, new, old)


def sum_vqip(p: Pollutants, t1: Tensor, t2: Tensor) -> Tensor:
    """core.py:83-116. Volume and additive columns add; non-additive columns blend
    ``(t2·V2 + t1·V1)/V`` when ``V > 0``, otherwise keep ``t1``."""
    if not p.non_additive:
        return t1 + t2
    if t1.ndim == 1 and t2.ndim == 1:
        if not torch.is_grad_enabled():
            out = t1 + t2
            vol = out[0].item()
            if vol > 0.0:
                v1 = t1[0].item()
                v2 = t2[0].item()
                for idx in p.non_additive_indices:
                    out[idx] = (t2[idx].item() * v2 + t1[idx].item() * v1) / vol
            else:
                for idx in p.non_additive_indices:
                    out[idx] = t1[idx]
            return out
        v1, v2 = t1[0], t2[0]
        vol = v1 + v2
        summed = t1 + t2
        if _scalar(vol) > 0.0:
            blended = (t2 * v2 + t1 * v1) / vol
            return torch.where(p.volume_or_additive_mask, summed, blended)
        return torch.where(p.volume_or_additive_mask, summed, t1)
    vol = t1[..., :1] + t2[..., :1]
    summed = t1 + t2
    pos = vol > 0
    if bool(pos.all()):
        blended = (t2 * t2[..., :1] + t1 * t1[..., :1]) / vol
        return torch.where(p.volume_or_additive_mask, summed, blended)
    if not bool(pos.any()):
        return torch.where(p.volume_or_additive_mask, summed, t1)
    blended = (t2 * t2[..., :1] + t1 * t1[..., :1]) / safe_den(vol)
    mixed = torch.where(p.non_additive_mask & pos, blended, t1)
    return torch.where(p.volume_or_additive_mask, summed, mixed)


def extract_vqip(p: Pollutants, t1: Tensor, t2: Tensor) -> Tensor:
    """core.py:150-178. Volume and additive columns subtract; non-additive keep ``t1``."""
    if not p.non_additive:
        return t1 - t2
    return torch.where(p.volume_or_additive_mask, t1 - t2, t1)


def _broadcast(t: Tensor, v) -> tuple[Tensor, Tensor]:
    """A VQIP ``(..., 1 + K)`` and a volume ``(...)`` brought to one batch shape."""
    if not isinstance(v, Tensor) or v.dtype != torch.float64:
        v = torch.as_tensor(v, dtype=torch.float64)
    t_batch = t.shape[:-1]
    if t_batch == v.shape:
        return t, v
    shape = broadcast_shapes(t_batch, v.shape)
    return t.expand(shape + t.shape[-1:]), v.expand(shape)


def v_distill_vqip(t: Tensor, v: Tensor) -> Tensor:
    """core.py:209-223. Remove volume ``v``; pollutants unchanged."""
    t, v = _broadcast(t, v)
    return torch.cat([t[..., :1] - v[..., None], t[..., 1:]], dim=-1)


def v_change_vqip(p: Pollutants, t: Tensor, v: Tensor) -> Tensor:
    """core.py:251-284. ``V > 0``: ``ratio = v/V``, volume ``V·ratio``, additive columns
    times ``ratio``; otherwise volume ``v`` and pollutants unchanged."""
    if t.ndim == 1:
        if not isinstance(v, Tensor):
            v = _f64(v)
        elif v.dtype != torch.float64:
            v = v.to(torch.float64)
        if v.ndim == 0:
            if not torch.is_grad_enabled():
                vol = t[0].item()
                if vol > 0.0:
                    out = t * (v.item() / vol)
                    for idx in p.non_additive_indices:
                        out[idx] = t[idx]
                    return out
                out = t.clone()
                out[0] = v
                return out
            vol = t[0]
            if _scalar(vol) > 0.0:
                scaled = t * (v / vol)
                return (
                    scaled
                    if not p.non_additive
                    else torch.where(p.volume_or_additive_mask, scaled, t)
                )
            v1 = v.unsqueeze(0)
            return v1 if p.K == 0 else torch.cat([v1, t[1:]], dim=0)
    t, v = _broadcast(t, v)
    v = v[..., None]
    vol = t[..., :1]
    pos = vol > 0
    if bool(pos.all()):
        scaled = t * (v / vol)
        return scaled if not p.non_additive else torch.where(p.volume_or_additive_mask, scaled, t)
    if not bool(pos.any()):
        return v if p.K == 0 else torch.cat([v, t[..., 1:]], dim=-1)
    ratio = v / safe_den(vol)
    scaled = (
        t * ratio if not p.non_additive else torch.where(p.volume_or_additive_mask, t * ratio, t)
    )
    return torch.where(pos, scaled, torch.cat([v, t[..., 1:]], dim=-1))


def ds_vqip(p: Pollutants, t1: Tensor, t2: Tensor) -> Tensor:
    """core.py:305-328. Volume and additive differences; non-additive columns 0."""
    if not p.non_additive:
        return t1 - t2
    return torch.where(p.volume_or_additive_mask, t1 - t2, torch.zeros_like(t1))


class PythonMathError(ArithmeticError):
    """Python's math, evaluated per instance (`python_per_instance`), failed on some
    instance: ``math.log`` of a non-positive number (``ValueError``), ``0 ** negative``
    (``ZeroDivisionError``), an overflow, or a complex power that becomes a ``TypeError`` in
    ``torch.tensor``. The original error is its ``__cause__``. Every caller replaces an inactive
    instance's argument by a safe one, so the failing instance is an active one, on which WSIMOD
    evaluates the same expression and raises too (N2)."""


def python_per_instance(function, *columns: list, shape: torch.Size) -> Tensor:
    """``function`` of each instance's Python floats (``columns``, flat lists of one length),
    as a float64 tensor of ``shape``: the per-instance Python math of Approach rule 1. A
    failure of the math, or of turning its results into a tensor, is a `PythonMathError`
    from the original error, so a caller can tell it from an error of noodl's own code."""
    try:
        values = [function(*args) for args in zip(*columns, strict=True)]
        return torch.tensor(values, dtype=torch.float64).reshape(shape)
    except (ArithmeticError, ValueError, TypeError) as error:
        raise PythonMathError(f"{type(error).__name__}: {error}") from error


def _pow(a: float, b: float) -> float:
    """Python's ``a ** b`` (``float.__pow__``, the C library's ``pow``)."""
    return a**b


class _PowPython(torch.autograd.Function):
    """``x ** y`` as Python evaluates it for floats (the C library's ``pow``), elementwise.

    IHACRES raises the moisture ratio to ``ihacres_p`` (``land.py:950``) and a treatment works
    raises its ``exponent`` to ``20 - T`` (``wtw.py:191-193``); ``torch.pow`` can
    differ from ``float.__pow__`` in the last bit, so the forward pass calls Python's, once per
    instance (the `noodl.apps.wsimod.storage.pow_half` pattern). An ``int`` exponent in
    WSIMOD (the default ``10``) is converted to a double by ``float.__pow__``, so the float
    exponent here is the same call. The gradient in ``x`` is ``y x^y / x`` wherever ``x != 0``:
    exact for a positive base, and for a negative base, which reaches the forward only with an
    integral ``y`` (the soil-moisture factor's negative ``thetaupp`` or ``thetalow``, Y65; a
    fractional ``y`` gives Python a complex number, and the forward raises). The gradient in
    ``y`` is ``x^y ln x`` where ``x > 0`` and 0 elsewhere (no real slope in ``y`` for a negative
    base). At ``x == 0`` (a saturated soil) both are 0: the slope there is documented, not
    propagated.
    """

    @staticmethod
    def forward(ctx, x: Tensor, y: Tensor) -> Tensor:
        xb, yb = torch.broadcast_tensors(x.detach(), y.detach())
        out = python_per_instance(
            _pow,
            xb.reshape(-1).tolist(),
            yb.reshape(-1).tolist(),
            shape=xb.shape,
        )
        ctx.save_for_backward(x, y, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor]:
        x, y, out = ctx.saved_tensors
        nonzero, positive = x != 0, x > 0
        one = torch.ones_like(x)
        zero = torch.zeros_like(grad)
        gx = torch.where(nonzero, grad * y * out / torch.where(nonzero, x, one), zero)
        gy = torch.where(positive, grad * out * torch.log(torch.where(positive, x, one)), zero)
        return gx.sum_to_size(x.shape), gy.sum_to_size(y.shape)


def pow_python(x: Tensor, y: Tensor) -> Tensor:
    """``x ** y`` bitwise as Python computes it for floats; gradient 0 where ``x == 0``, and in
    ``y`` also where ``x < 0`` (`_PowPython`)."""
    if not isinstance(x, Tensor) or x.dtype != torch.float64:
        x = torch.as_tensor(x, dtype=torch.float64)
    if not isinstance(y, Tensor) or y.dtype != torch.float64:
        y = torch.as_tensor(y, dtype=torch.float64)
    if not torch.is_grad_enabled():
        xb, yb = torch.broadcast_tensors(x.detach(), y.detach())
        return python_per_instance(
            _pow,
            xb.reshape(-1).tolist(),
            yb.reshape(-1).tolist(),
            shape=xb.shape,
        )
    return _PowPython.apply(x, y)


def _unary_python(name: str, function, slope):
    """The autograd function of ``function`` with derivative ``slope(x)``."""

    class Op(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: Tensor) -> Tensor:
            ctx.save_for_backward(x)
            return python_per_instance(function, x.detach().reshape(-1).tolist(), shape=x.shape)

        @staticmethod
        @once_differentiable
        def backward(ctx, grad: Tensor) -> Tensor:
            (x,) = ctx.saved_tensors
            return grad * slope(x)

    Op.__name__ = Op.__qualname__ = name
    return Op


_LogPython = _unary_python("_LogPython", math.log, lambda x: 1.0 / x)
_Log10Python = _unary_python("_Log10Python", math.log10, lambda x: 1.0 / (x * math.log(10.0)))
_SinPython = _unary_python("_SinPython", math.sin, torch.cos)


def log_python(x: Tensor) -> Tensor:
    """``math.log`` per instance, bitwise Python's; ``d/dx = 1/x``."""
    if not isinstance(x, Tensor) or x.dtype != torch.float64:
        x = torch.as_tensor(x, dtype=torch.float64)
    if not torch.is_grad_enabled():
        return python_per_instance(math.log, x.detach().reshape(-1).tolist(), shape=x.shape)
    return _LogPython.apply(x)


def log10_python(x: Tensor) -> Tensor:
    """``math.log10`` per instance, bitwise Python's; ``d/dx = 1/(x ln 10)``."""
    if not isinstance(x, Tensor) or x.dtype != torch.float64:
        x = torch.as_tensor(x, dtype=torch.float64)
    if not torch.is_grad_enabled():
        return python_per_instance(math.log10, x.detach().reshape(-1).tolist(), shape=x.shape)
    return _Log10Python.apply(x)


def sin_python(x: Tensor) -> Tensor:
    """``math.sin`` per instance, bitwise Python's; ``d/dx = cos x``."""
    if not isinstance(x, Tensor) or x.dtype != torch.float64:
        x = torch.as_tensor(x, dtype=torch.float64)
    if not torch.is_grad_enabled():
        return python_per_instance(math.sin, x.detach().reshape(-1).tolist(), shape=x.shape)
    return _SinPython.apply(x)
