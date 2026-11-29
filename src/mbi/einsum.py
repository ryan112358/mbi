"""Semiring-generalized einsum primitives for JAX arrays.

Provides the ``Semiring`` dataclass with built-in ``STANDARD``,
``LOG_SUM_EXP``, and ``MAX_PLUS`` instances, along with ``dot_general``,
``einsum``, ``direct_einsum``, ``scan_einsum``, and ``plan_sequential_axes``.
"""

from collections.abc import Callable, Sequence
import dataclasses
import functools
import math
from typing import Any

import jax
from jax._src.core import Literal
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class Semiring:
  """Algebraic semiring for generalized tensor contractions.

  Attributes:
    combine: Binary elementwise product (e.g., ``jnp.multiply`` or ``jnp.add``).
    reduce: Axis reduction (e.g., ``jnp.sum``, ``logsumexp``, or ``jnp.max``).
    add: Binary accumulator matching ``reduce`` for sequential scans.
    zero: Additive identity scalar for ``add``.
  """

  combine: Callable[[jax.Array, jax.Array], jax.Array]
  reduce: Callable[[jax.Array, int | Sequence[int]], jax.Array]
  add: Callable[[jax.Array, jax.Array], jax.Array]
  zero: float


def _safe_logsumexp(a: jax.Array, axis: int | Sequence[int]) -> jax.Array:
  """Computes logsumexp while keeping gradients finite on all -inf slices."""
  # Double-where keeps backward gradients finite (0) when an entire slice is
  # -inf, e.g. from constraints or sharding an eliminated axis across devices.
  axes = (axis,) if isinstance(axis, int) else tuple(axis)
  all_neg_inf = jnp.isneginf(jnp.max(a, axis=axes, keepdims=True))
  lse = jax.scipy.special.logsumexp(jnp.where(all_neg_inf, 0.0, a), axis=axes)
  return jnp.where(jnp.squeeze(all_neg_inf, axis=axes), -jnp.inf, lse)


def _p_logsumexp(val: jax.Array, axes: tuple[str, ...]) -> jax.Array:
  """Computes a cross-device logsumexp with finite gradients on -inf slices."""
  m = jax.lax.pmax(jax.lax.stop_gradient(val), axes)
  all_neg_inf = jnp.isneginf(m)
  shift = jnp.where(all_neg_inf, 0.0, m)
  s = jax.lax.psum(jnp.exp(val - shift), axes)
  safe_s = jnp.where(all_neg_inf, 1.0, s)
  return jnp.where(all_neg_inf, -jnp.inf, m + jnp.log(safe_s))


STANDARD = Semiring(combine=jnp.multiply, reduce=jnp.sum, add=jnp.add, zero=0.0)
LOG_SUM_EXP = Semiring(
    combine=jnp.add,
    reduce=_safe_logsumexp,
    add=jnp.logaddexp,
    zero=-jnp.inf,
)
MAX_PLUS = Semiring(
    combine=jnp.add, reduce=jnp.max, add=jnp.maximum, zero=-jnp.inf
)


def _canonicalize_dot(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
) -> tuple[jax.Array, jax.Array, tuple[int, ...]]:
  # Permute and reshape lhs to (B, M, K) and rhs to (B, K, N).
  (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
  lhs_o = [i for i in range(lhs.ndim) if i not in set(lhs_c) | set(lhs_b)]
  rhs_o = [i for i in range(rhs.ndim) if i not in set(rhs_c) | set(rhs_b)]
  b_shape = tuple(lhs.shape[i] for i in lhs_b)
  m_shape = tuple(lhs.shape[i] for i in lhs_o)
  n_shape = tuple(rhs.shape[i] for i in rhs_o)
  k_shape = tuple(lhs.shape[i] for i in lhs_c)
  a = jnp.transpose(lhs, list(lhs_b) + lhs_o + list(lhs_c)).reshape(
      math.prod(b_shape), math.prod(m_shape), math.prod(k_shape)
  )
  b = jnp.transpose(rhs, list(rhs_b) + list(rhs_c) + rhs_o).reshape(
      math.prod(b_shape), math.prod(k_shape), math.prod(n_shape)
  )
  return a, b, b_shape + m_shape + n_shape


def _semiring_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
    *,
    combine_fn: Callable[[jax.Array, jax.Array], jax.Array],
    reduce_fn: Callable[[jax.Array, int | Sequence[int]], jax.Array],
) -> jax.Array:
  """Broadcasts lhs and rhs, applies combine_fn, and reduces contracted dims."""
  del precision, preferred_element_type  # unused
  a, b, out_shape = _canonicalize_dot(lhs, rhs, dimension_numbers)
  # Combine on (B, M, N, K) so the contracted reduction sits on trailing axis 3.
  combined = combine_fn(a[:, :, None, :], jnp.swapaxes(b, 1, 2)[:, None, :, :])
  if not dimension_numbers[0][0]:
    return combined.reshape(out_shape)
  return reduce_fn(combined, 3).reshape(out_shape)


def dot_general(
    lhs: jax.typing.ArrayLike,
    rhs: jax.typing.ArrayLike,
    dimension_numbers: jax.lax.DotDimensionNumbers,
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
    *,
    semiring: Semiring = STANDARD,
) -> jax.Array:
  """Computes a generalized dot product of two arrays over a semiring.

  Args:
    lhs: Left-hand side array-like input.
    rhs: Right-hand side array-like input.
    dimension_numbers: Contraction and batch dimension numbers.
    precision: Optional precision forwarded on the ``STANDARD`` fast path.
    preferred_element_type: Optional output dtype on the ``STANDARD`` fast path.
    semiring: Semiring specifying the combine and reduce operations.

  Returns:
    Result of the generalized dot product.
  """
  dtype = jnp.result_type(lhs, rhs)
  lhs_arr = jnp.asarray(lhs, dtype=dtype)
  rhs_arr = jnp.asarray(rhs, dtype=dtype)
  if semiring == STANDARD:
    return jax.lax.dot_general(
        lhs_arr,
        rhs_arr,
        dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )
  return _semiring_dot_general(
      lhs_arr,
      rhs_arr,
      dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      combine_fn=semiring.combine,
      reduce_fn=semiring.reduce,
  )


def _rewrite_reduce_sum(
    fn: Callable[..., jax.Array],
    operands: Sequence[jax.typing.ArrayLike],
    reduce_fn: Callable[[jax.Array, int | Sequence[int]], jax.Array],
) -> jax.Array:
  """Traces fn and replaces every reduce_sum primitive with reduce_fn."""
  closed_jaxpr = jax.make_jaxpr(fn)(*operands)
  env: dict[Any, Any] = dict(zip(closed_jaxpr.jaxpr.invars, operands))
  env.update(zip(closed_jaxpr.jaxpr.constvars, closed_jaxpr.consts))

  for eqn in closed_jaxpr.jaxpr.eqns:
    invals = [
        var.val if isinstance(var, Literal) else env[var] for var in eqn.invars
    ]
    if eqn.primitive.name == "reduce_sum":
      outvals = [reduce_fn(invals[0], eqn.params["axes"])]
    else:
      try:
        bind_params = eqn.primitive.get_bind_params(eqn.params)
        if isinstance(bind_params, tuple) and len(bind_params) == 2:
          subfuns, bind_params = bind_params
        else:
          subfuns = []
      except AttributeError:
        subfuns = []
        bind_params = eqn.params
      ans = eqn.primitive.bind(*subfuns, *invals, **bind_params)
      outvals = ans if eqn.primitive.multiple_results else [ans]
    for outvar, outval in zip(eqn.outvars, outvals):
      env[outvar] = outval

  outvar = closed_jaxpr.jaxpr.outvars[0]
  return outvar.val if isinstance(outvar, Literal) else env[outvar]


def _balanced_logsumexp_dot_general(
    lhs: jax.Array,
    rhs: jax.Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: jax.typing.DTypeLike | None = None,
) -> jax.Array:
  # Log-space dot_general using shared-axis balancing and dynamic +B bias
  # to run true matrix contractions via jnp.matmul.
  (lhs_c, _), (lhs_b, _) = dimension_numbers
  if not lhs_c or len(lhs_c) + len(lhs_b) in (lhs.ndim, rhs.ndim):
    return _semiring_dot_general(
        lhs, rhs, dimension_numbers, combine_fn=jnp.add, reduce_fn=jnp.sum
    )

  a, b, out_shape = _canonicalize_dot(lhs, rhs, dimension_numbers)
  # Rescaling shifts (c, sa, sb, bias) cancel identically in the forward
  # value, so stop_gradient gives exact derivatives and avoids NaN leaks.
  ka, kb = jnp.max(a, axis=1), jnp.max(b, axis=2)
  valid = jnp.isfinite(ka) & jnp.isfinite(kb)
  c = jax.lax.stop_gradient(
      0.5 * (jnp.where(valid, ka, 0.0) - jnp.where(valid, kb, 0.0))
  ).astype(a.dtype)
  a, b = a - c[:, None, :], b + c[:, :, None]

  ma = jnp.max(a, axis=2, keepdims=True)
  mb = jnp.max(b, axis=1, keepdims=True)
  sa = jax.lax.stop_gradient(jnp.where(jnp.isneginf(ma), 0.0, ma))
  sb = jax.lax.stop_gradient(jnp.where(jnp.isneginf(mb), 0.0, mb))

  # Minimal exponent bias to prevent underflow (0 on normal spans to avoid
  # float32 cancellation in log(prod) - 2*bias).
  finfo = jnp.finfo(a.dtype)
  max_exp = float(np.log(float(finfo.max))) - 5.0
  min_norm = -float(np.log(float(finfo.tiny))) - 5.0
  b_max = max(0.0, 0.5 * (max_exp - math.log(max(a.shape[2], 1))))
  span_a = jnp.max(jnp.where(jnp.isfinite(a), sa - a, 0.0))
  span_b = jnp.max(jnp.where(jnp.isfinite(b), sb - b, 0.0))
  b_need = jnp.maximum(
      jnp.maximum(span_a - min_norm, span_b - min_norm),
      0.5 * (span_a + span_b - min_norm),
  )
  bias = jax.lax.stop_gradient(jnp.clip(b_need, 0.0, b_max)).astype(a.dtype)

  prod = jnp.matmul(
      jnp.exp(a - sa + bias),
      jnp.exp(b - sb + bias),
      precision=precision,
      preferred_element_type=preferred_element_type,
  )
  # Double-where keeps backward gradients finite when an entire slice is -inf.
  zero = prod == 0.0
  safe_log = jnp.where(zero, -jnp.inf, jnp.log(jnp.where(zero, 1.0, prod)))
  return (safe_log + sa + sb - 2.0 * bias).reshape(out_shape)


def einsum(
    subscripts: str,
    *operands: jax.typing.ArrayLike,
    semiring: Semiring = STANDARD,
    optimize: str | bool | list[tuple[int, ...]] = "auto",
    precision: jax.lax.PrecisionLike = None,
    max_intermediate_gb: float | None = None,
    balanced: bool = False,
    sharded: bool = False,
) -> jax.Array:
  """Computes a generalized einsum over the given semiring.

  Args:
    subscripts: Einsum subscripts string.
    *operands: Arrays to contract.
    semiring: Semiring specifying the combine and reduce operations.
    optimize: Contraction order strategy passed to ``jnp.einsum``.
    precision: Optional precision forwarded to ``jnp.einsum``.
    max_intermediate_gb: Optional GB budget for intermediates; when set,
      automatically scans over axes via ``plan_sequential_axes`` as needed.
    balanced: If True (``LOG_SUM_EXP`` only), accelerate matrix contractions
      via balanced matmuls (fast, ``-inf``-safe, up to ~1,400 nats in float64).
    sharded: If True, shard axes across all JAX devices via ``jax.shard_map``.

  Returns:
    Result of the einsum contraction.
  """
  if balanced:
    if semiring != LOG_SUM_EXP:
      raise ValueError("balanced=True only supports LOG_SUM_EXP.")
    dtype = jnp.result_type(*operands, jnp.float32)
    operands = tuple(jnp.asarray(x, dtype=dtype) for x in operands)

  if sharded:
    inner = functools.partial(
        einsum,
        optimize=optimize,
        precision=precision,
        max_intermediate_gb=max_intermediate_gb,
        balanced=balanced,
    )
    return _sharded_einsum(
        subscripts, *operands, semiring=semiring, einsum_fn=inner
    )

  if max_intermediate_gb is not None:
    itemsize = jnp.result_type(*operands).itemsize
    max_elements = max(1, int(max_intermediate_gb * 1e9) // itemsize)
    plan_opt = optimize if isinstance(optimize, (str, bool)) else "auto"
    shapes = [jnp.shape(x) for x in operands]
    sequential = plan_sequential_axes(
        subscripts, shapes, max_elements, optimize=plan_opt
    )
    inner = functools.partial(
        einsum,
        optimize=optimize,
        precision=precision,
        balanced=balanced,
    )
    return scan_einsum(
        subscripts,
        *operands,
        sequential=sequential,
        semiring=semiring,
        einsum_fn=inner,
    )

  if semiring == STANDARD:
    return jnp.einsum(
        subscripts, *operands, optimize=optimize, precision=precision
    )

  # Trace with jnp.sum so reduce_sum inside semiring.reduce (e.g. logsumexp)
  # is not rewritten recursively.
  dot_fn = (
      _balanced_logsumexp_dot_general
      if balanced
      else functools.partial(
          _semiring_dot_general, combine_fn=semiring.combine, reduce_fn=jnp.sum
      )
  )

  def f(*args):
    return jnp.einsum(
        subscripts,
        *args,
        optimize=optimize,
        precision=precision,
        _dot_general=dot_fn,
    )

  return _rewrite_reduce_sum(f, operands, semiring.reduce)


def _axis_name_to_dim(axis_names: str, axis_name: str) -> int | None:
  """Returns the index of axis_name in axis_names, or None if not found."""
  if axis_name in axis_names:
    return axis_names.index(axis_name)
  return None


def _get_subarrays(
    arrays: Sequence[jax.Array], ax_dims: list[int | None], index: Any
) -> tuple[jax.Array, ...]:
  """Return a slice of each array along the given axis at the given index.

  Example:
    >>> A = jnp.arange(6).reshape(2, 3)
    >>> B = jnp.arange(8).reshape(2, 4)
    >>> C = jnp.arange(12).reshape(3, 4)
    >>> X, Y, Z = _get_subarrays([A, B, C], [1, None, 0], 2)
    >>> jnp.allclose(A[:,2], X) & jnp.allclose(B, Y) & jnp.allclose(C[2,:], Z)
    Array(True, dtype=bool)

  Args:
    arrays: Sequence of arrays.
    ax_dims: Axis index to slice for each array, or None to keep unchanged.
    index: Index to slice at.

  Returns:
    Tuple of sliced arrays.
  """
  ans = []
  for array, dim in zip(arrays, ax_dims):
    if dim is None:
      ans.append(array)
    else:
      idx = tuple(slice(None) if i != dim else index for i in range(array.ndim))
      ans.append(array[idx])
  return tuple(ans)


def _parse_formula(
    formula: str, shapes: Sequence[tuple[int, ...]]
) -> tuple[list[str], str, dict[str, int]]:
  """Parses an explicit 'in1,in2->out' formula and infers axis sizes."""
  in_str, out_str = formula.replace(" ", "").split("->")
  in_terms = in_str.split(",")
  sizes = {
      ch: dim
      for term, sh in zip(in_terms, shapes, strict=True)
      for ch, dim in zip(term, sh, strict=True)
  }
  return in_terms, out_str, sizes


def scan_einsum(
    formula: str,
    *arrays: jax.typing.ArrayLike,
    sequential: str = "",
    semiring: Semiring = STANDARD,
    einsum_fn: Callable[..., jax.Array] = einsum,
    **kwargs,
) -> jax.Array:
  """Executes an einsum sequentially across specified axes to bound memory.

  Args:
    formula: Explicit einsum formula of the form ``"in1,in2->out"``.
    *arrays: Input arrays to contract.
    sequential: Axis labels to loop over sequentially via ``lax.map`` /
      ``lax.scan``.
    semiring: Semiring forwarded to ``einsum_fn`` and used for accumulation.
    einsum_fn: Inner contraction callable accepting ``semiring=`` (default:
      ``einsum``).
    **kwargs: Extra keyword arguments forwarded to ``einsum_fn``.

  Returns:
    The contracted array.
  """
  arrs = tuple(jnp.asarray(a) for a in arrays)
  if not sequential:
    return einsum_fn(formula, *arrs, semiring=semiring, **kwargs)

  ax = sequential[0]
  if ax not in formula:
    raise ValueError(f"Sequential axis '{ax}' not found.")

  input_axes, output_axes, shapes = _parse_formula(
      formula, [a.shape for a in arrs]
  )
  ax_dims = [_axis_name_to_dim(names, ax) for names in input_axes]

  loop = jnp.arange(shapes[ax])
  new_formula = formula.replace(ax, "")

  def small_einsum(i):
    new_arrays = _get_subarrays(arrs, ax_dims, i)
    return scan_einsum(
        new_formula,
        *new_arrays,
        sequential=sequential[1:],
        semiring=semiring,
        einsum_fn=einsum_fn,
        **kwargs,
    )

  if ax in output_axes:
    mapped = jax.lax.map(small_einsum, loop)
    return jnp.moveaxis(mapped, 0, output_axes.index(ax))

  dtype = jnp.result_type(*arrs)
  out_shape = tuple(shapes[i] for i in output_axes)
  init = jnp.full(out_shape, semiring.zero, dtype=dtype)
  return jax.lax.scan(
      lambda carry, i: (semiring.add(carry, small_einsum(i)), ()), init, loop
  )[0]


def _shard_mesh(sizes: dict[str, int], out_axes: str) -> jax.sharding.Mesh:
  """Builds a device mesh assigning prime factors of device count to axes."""
  # Prefer eliminated axes (psum/pmax over all_gather), minimal padding growth,
  # and larger chunks.
  axes = {a: 1 for a in sizes}
  n, d = jax.device_count(), 2

  def _key(a: str) -> tuple[bool, bool, float, int]:
    cur = math.ceil(sizes[a] / axes[a])
    ratio = math.ceil(sizes[a] / (axes[a] * d)) / cur
    return (ratio == 1, a in out_axes, ratio, -cur)

  while n > 1:
    while n % d == 0:
      axes[min(sizes, key=_key)] *= d
      n //= d
    d += 1
  axes = {a: k for a, k in axes.items() if k > 1}
  devices = np.array(jax.devices()).reshape(tuple(axes.values()))
  return jax.sharding.Mesh(devices, tuple(axes))


_COLLECTIVES: dict[
    Callable[[jax.Array, jax.Array], jax.Array], Callable[..., jax.Array]
] = {
    jnp.add: jax.lax.psum,
    jnp.maximum: jax.lax.pmax,
    jnp.minimum: jax.lax.pmin,
    jnp.logaddexp: _p_logsumexp,
}


def _sharded_einsum(
    formula: str,
    *arrays: jax.typing.ArrayLike,
    semiring: Semiring = STANDARD,
    einsum_fn: Callable[..., jax.Array] = einsum,
    **kwargs,
) -> jax.Array:
  """Executes an einsum sharded across all JAX devices via jax.shard_map."""
  collective = _COLLECTIVES.get(semiring.add)
  if collective is None:
    raise ValueError(f"sharded=True does not support {semiring}.")
  arrs = tuple(jnp.asarray(a) for a in arrays)
  in_terms, out_axes, sizes = _parse_formula(formula, [a.shape for a in arrs])
  if jax.device_count() == 1 or not sizes:
    return einsum_fn(formula, *arrs, semiring=semiring, **kwargs)

  mesh = _shard_mesh(sizes, out_axes)
  chunks = {a: math.ceil(sizes[a] / d) for a, d in mesh.shape.items()}
  elim = tuple(a for a in mesh.axis_names if a not in out_axes)
  kept = [a for a in mesh.axis_names if a in out_axes]

  def _slice(arr: jax.Array, term: str) -> jax.Array:
    # Right-pad each sharded axis with semiring.zero so its length is a
    # multiple of the mesh dimension, then extract this device's contiguous
    # chunk along that axis using axis_index.
    for i, a in enumerate(term):
      if a in mesh.shape:
        pad = mesh.shape[a] * chunks[a] - sizes[a]
        if pad:
          widths = [(0, pad if j == i else 0) for j in range(arr.ndim)]
          arr = jnp.pad(arr, widths, constant_values=semiring.zero)
        start = jax.lax.axis_index(a) * chunks[a]
        arr = jax.lax.dynamic_slice_in_dim(arr, start, chunks[a], axis=i)
    return arr

  def _kernel(xs: tuple[jax.Array, ...]) -> jax.Array:
    # Each device slices its local shard, runs einsum_fn locally, reduces
    # eliminated sharded axes across devices, and all-gathers/trims kept axes.
    local = [_slice(x, term) for x, term in zip(xs, in_terms)]
    val = einsum_fn(formula, *local, semiring=semiring, **kwargs)
    if elim:
      val = collective(val, elim)
    for a in kept:
      axis = out_axes.index(a)
      val = jax.lax.all_gather(val, a, axis=axis, tiled=True)
      val = jax.lax.slice_in_dim(val, 0, sizes[a], axis=axis)
    return val

  sharded_kernel = jax.shard_map(
      _kernel,
      mesh=mesh,
      in_specs=jax.P(),
      out_specs=jax.P(),
      check_vma=False,
  )
  return sharded_kernel(arrs)


def direct_einsum(
    subscripts: str,
    *operands: jax.typing.ArrayLike,
    semiring: Semiring = STANDARD,
) -> jax.Array:
  """Computes an einsum by materializing the joint tensor and reducing once.

  Args:
    subscripts: Explicit einsum formula of the form ``"in1,in2->out"``.
    *operands: Arrays to contract.
    semiring: Semiring specifying the combine and reduce operations.

  Returns:
    Result of the contraction.
  """
  arrs = [jnp.asarray(x) for x in operands]
  in_terms, out_str, sizes = _parse_formula(subscripts, [a.shape for a in arrs])

  # Place output axes first so trailing eliminated axes reduce without a transpose.
  all_axes = list(out_str) + [ch for ch in sorted(sizes) if ch not in out_str]
  pos = {ch: i for i, ch in enumerate(all_axes)}

  def _expand(term: str, arr: jax.Array) -> jax.Array:
    if not term:
      return jnp.reshape(arr, (1,) * len(all_axes))
    order = sorted(range(len(term)), key=lambda i: pos[term[i]])
    aligned = jnp.transpose(arr, order)
    bcast = tuple(sizes[ch] if ch in term else 1 for ch in all_axes)
    return jnp.reshape(aligned, bcast)

  combined = functools.reduce(
      semiring.combine, (_expand(t, a) for t, a in zip(in_terms, arrs))
  )
  elim = tuple(range(len(out_str), len(all_axes)))
  return semiring.reduce(combined, elim) if elim else combined


def plan_sequential_axes(
    formula: str,
    shapes: Sequence[tuple[int, ...]],
    max_intermediate_elements: int,
    *,
    optimize: str | bool = "auto",
) -> str:
  """Plans sequential axes to keep the largest einsum intermediate within budget.

  Greedily peels the smallest axis belonging to the largest tensor in the
  ``jnp.einsum_path`` contraction tree until the peak intermediate has at most
  ``max_intermediate_elements`` entries.

  Args:
    formula: Explicit einsum formula of the form ``"in1,in2->out"``.
    shapes: Shape tuple for each input operand in ``formula``.
    max_intermediate_elements: Maximum allowed elements in any intermediate.
    optimize: Contraction order strategy passed to ``jnp.einsum_path``.

  Returns:
    String of axis labels to execute sequentially in ``scan_einsum``.
  """
  in_terms, out_str, sizes = _parse_formula(formula, shapes)
  peeled: list[str] = []

  def _size(term: str) -> int:
    return math.prod(sizes[c] for c in term)

  while True:
    non_empty = [t for t in in_terms if t]
    all_terms = non_empty + [out_str]
    if len(non_empty) >= 2:
      clean_formula = ",".join(non_empty) + "->" + out_str
      # Zero-stride views avoid allocating arrays while satisfying ArrayLike.
      views = [
          np.broadcast_to(np.float32(0), tuple(sizes[c] for c in t))
          for t in non_empty
      ]
      _, info = jnp.einsum_path(clean_formula, *views, optimize=optimize)
      all_terms += [
          step.split("->")[1] for _, _, step, _, _ in info.contraction_list
      ]

    peak = max(all_terms, key=_size)
    if _size(peak) <= max_intermediate_elements:
      break
    candidates = [c for c in set(peak) if sizes[c] > 1]
    if not candidates:
      break
    # Peel the smallest axis so the scan loop stays short and inner ops stay wide.
    ax = min(candidates, key=lambda c: (sizes[c], c))
    peeled.append(ax)
    in_terms = [t.replace(ax, "") for t in in_terms]
    out_str = out_str.replace(ax, "")

  return "".join(peeled)
