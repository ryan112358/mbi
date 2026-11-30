import functools
import itertools
import os
import unittest
from unittest import mock

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
from mbi.einsum import (
    Semiring,
    _direct_einsum,
    _plan_sequential_axes,
    _scan_einsum,
    _semiring_dot_general,
    _shard_mesh,
    einsum,
)
import numpy as np
from parameterized import parameterized

_MIN_MAX = Semiring(
    combine=jnp.maximum, reduce=jnp.min, add=jnp.minimum, zero=jnp.inf
)
_MAX_PRODUCT = Semiring(
    combine=jnp.multiply, reduce=jnp.max, add=jnp.maximum, zero=0.0
)

_SEMIRINGS = [
    ("standard", Semiring.STANDARD),
    ("logsumexp", Semiring.LOG_SUM_EXP),
    ("max_plus", Semiring.MAX_PLUS),
    ("max_product", _MAX_PRODUCT),
]
_LOG_SEMIRINGS = [
    ("logsumexp", Semiring.LOG_SUM_EXP),
    ("max_plus", Semiring.MAX_PLUS),
]


def _scan_planned(
    formula, *operands, semiring=Semiring.STANDARD, budget=16, inner=einsum
):
  axes = _plan_sequential_axes(formula, [x.shape for x in operands], budget)
  return _scan_einsum(
      formula,
      *operands,
      sequential=axes,
      semiring=semiring,
      einsum_fn=inner,
  )


def _scan_all_axes(formula, *operands, semiring=Semiring.STANDARD):
  in_part, out_part = formula.split("->")
  # Reverse order puts late output axes first, covering moveaxis pos >= 2.
  axes = "".join(dict.fromkeys(reversed(in_part.replace(",", "") + out_part)))
  return _scan_einsum(formula, *operands, sequential=axes, semiring=semiring)


def _run(engine, formula, operands, semiring):
  return jax.jit(lambda *xs: engine(formula, *xs, semiring=semiring))(*operands)


_ENGINES = [
    ("einsum_auto", einsum),
    ("einsum_greedy", functools.partial(einsum, optimize="greedy")),
    ("einsum_optimal", functools.partial(einsum, optimize="optimal")),
    ("einsum_budget", functools.partial(einsum, max_intermediate_gb=64e-9)),
    ("scan_none", functools.partial(_scan_einsum, sequential="")),
    (
        "scan_planned_direct",
        functools.partial(_scan_planned, inner=_direct_einsum),
    ),
    ("scan_all", _scan_all_axes),
    ("einsum_sharded", functools.partial(einsum, sharded=True)),
    (
        "einsum_sharded_budget",
        functools.partial(einsum, sharded=True, max_intermediate_gb=64e-9),
    ),
]
_EXP_MATMUL_ENGINES = [
    ("einsum_exp_matmul", functools.partial(einsum, exp_matmul=True)),
    (
        "einsum_exp_matmul_budget",
        functools.partial(einsum, exp_matmul=True, max_intermediate_gb=64e-9),
    ),
    (
        "einsum_sharded_exp_matmul",
        functools.partial(einsum, sharded=True, exp_matmul=True),
    ),
]
_LOG_SUM_EXP_ENGINES = _ENGINES + _EXP_MATMUL_ENGINES
_ALL_LOG_SUM_EXP_ENGINES = [("direct", _direct_einsum)] + _LOG_SUM_EXP_ENGINES

_FORMULAS = [
    ("chain5", "ab,bc,cd,de->ae", {"a": 3, "b": 4, "c": 5, "d": 3, "e": 4}),
    ("cycle4", "ab,bc,cd,ad->bd", {"a": 3, "b": 4, "c": 5, "d": 3}),
    ("k4", "ab,ac,ad,bc,bd,cd->ab", {"a": 3, "b": 4, "c": 3, "d": 5}),
    ("outer_reduce", "ab,c->ac", {"a": 3, "b": 4, "c": 5}),
    ("broadcast_mul", "ab,b->ab", {"a": 3, "b": 4}),
    ("scalar_mix", ",ab,bc->ac", {"a": 3, "b": 4, "c": 5}),
    ("scalar_out", "ij,jk,ki->", {"i": 2, "j": 3, "k": 2}),
    ("single_reduce", "abc->a", {"a": 3, "b": 4, "c": 5}),
    ("transpose", "ab->ba", {"a": 3, "b": 4}),
    ("identity", "a->a", {"a": 4}),
    ("size_one", "ijk,jkl->il", {"i": 2, "j": 1, "k": 3, "l": 4}),
    ("out_pos_ge2", "ab,bc,cd->acd", {"a": 2, "b": 3, "c": 4, "d": 5}),
]
_SEMIRING_FORMULAS = [
    ("k4", "ab,ac,ad,bc,bd,cd->ab", {"a": 3, "b": 4, "c": 3, "d": 5}),
    ("outer_reduce", "ab,c->ac", {"a": 3, "b": 4, "c": 5}),
]

_DOT_GENERAL_CASES = [
    ("vec_vec", (3,), (3,), (([0], [0]), ([], [])), "i,i->"),
    ("mat_vec", (2, 3), (3,), (([1], [0]), ([], [])), "ij,j->i"),
    ("mat_mat", (2, 3), (3, 4), (([1], [0]), ([], [])), "ij,jk->ik"),
    (
        "batch_mm",
        (2, 3, 4),
        (2, 4, 5),
        (([2], [1]), ([0], [0])),
        "bij,bjk->bik",
    ),
    ("outer", (2, 3), (4, 5), (([], []), ([], [])), "ab,cd->abcd"),
    ("scalar_scalar", (), (), (([], []), ([], [])), ",->"),
    ("scalar_vec", (), (3,), (([], []), ([], [])), ",i->i"),
    ("vec_scalar", (3,), (), (([], []), ([], [])), "i,->i"),
    (
        "multi_dim",
        (2, 3, 2, 2, 3),
        (2, 4, 2, 2, 3),
        (((2, 3, 4), (2, 3, 4)), ((0,), (0,))),
        "bmcde,bncde->bmn",
    ),
]


def _make_operands(formula, sizes, semiring=Semiring.STANDARD, seed=0):
  rng = np.random.default_rng(seed)
  in_terms = formula.split("->")[0].split(",")
  operands = [
      jnp.asarray(rng.normal(size=tuple(sizes[c] for c in t))) for t in in_terms
  ]
  if semiring is _MAX_PRODUCT:
    # Max-product is only distributive over non-negative values.
    operands = [jnp.abs(x) for x in operands]
  return operands


class TestDotGeneral(unittest.TestCase):

  @parameterized.expand([
      (f"{name}_{s_name}", l_shape, r_shape, dims, formula, sr)
      for name, l_shape, r_shape, dims, formula in _DOT_GENERAL_CASES
      for s_name, sr in _SEMIRINGS
  ])
  def test_matches_direct_einsum(
      self, _name, l_shape, r_shape, dims, formula, semiring
  ):
    rng = np.random.default_rng(0)
    lhs = jnp.asarray(rng.normal(size=l_shape))
    rhs = jnp.asarray(rng.normal(size=r_shape))
    if semiring is _MAX_PRODUCT:
      lhs, rhs = jnp.abs(lhs), jnp.abs(rhs)
    actual = _semiring_dot_general(
        lhs, rhs, dims, combine_fn=semiring.combine, reduce_fn=semiring.reduce
    )
    expected = _direct_einsum(formula, lhs, rhs, semiring=semiring)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

  def test_custom_min_max_semiring(self):
    lhs = jnp.array([[1, 6], [5, 2]])
    rhs = jnp.array([[4, 3], [0, 7]])
    expected = jnp.array([[4, 3], [2, 5]])
    actual = _semiring_dot_general(
        lhs,
        rhs,
        (([1], [0]), ([], [])),
        combine_fn=_MIN_MAX.combine,
        reduce_fn=_MIN_MAX.reduce,
    )
    np.testing.assert_array_equal(actual, expected)

  def test_empty_contraction_skips_reduce_sum_and_preserves_neg_inf_grad(self):
    def loss(u):
      out = einsum(
          "a,b->ab", u, jnp.array([1.0, 2.0]), semiring=Semiring.LOG_SUM_EXP
      )
      return jnp.sum(jnp.where(jnp.isfinite(out), out, 0.0))

    grad = jax.grad(loss)(jnp.array([0.0, -jnp.inf]))
    np.testing.assert_allclose(grad, jnp.array([2.0, 0.0]))

    jaxpr = jax.make_jaxpr(
        lambda x, y: _semiring_dot_general(
            x, y, (([], []), ([], [])), combine_fn=jnp.add, reduce_fn=jnp.sum
        )
    )(jnp.ones((2,)), jnp.ones((3,)))
    prims = [eqn.primitive.name for eqn in jaxpr.jaxpr.eqns]
    self.assertNotIn("reduce_sum", prims)


class TestEinsumEngines(unittest.TestCase):

  def test_semirings_are_hashable(self):
    self.assertEqual(
        len({Semiring.STANDARD, Semiring.LOG_SUM_EXP, Semiring.MAX_PLUS}), 3
    )

  @parameterized.expand(_FORMULAS)
  def test_direct_matches_jnp_einsum_and_exp_log(self, _name, formula, sizes):
    operands = _make_operands(formula, sizes, seed=7)
    np.testing.assert_allclose(
        _direct_einsum(formula, *operands),
        jnp.einsum(formula, *operands),
        rtol=1e-5,
        atol=1e-5,
    )
    exp_operands = [jnp.exp(x) for x in operands]
    np.testing.assert_allclose(
        _direct_einsum(formula, *operands, semiring=Semiring.LOG_SUM_EXP),
        jnp.log(jnp.einsum(formula, *exp_operands)),
        rtol=1e-5,
        atol=1e-5,
    )

  @parameterized.expand([
      (f"{e_name}_{f_name}", engine, formula, sizes)
      for (e_name, engine), (f_name, formula, sizes) in itertools.product(
          _LOG_SUM_EXP_ENGINES, _FORMULAS
      )
  ])
  def test_engine_matches_direct_across_formulas(
      self, _name, engine, formula, sizes
  ):
    operands = _make_operands(formula, sizes, Semiring.LOG_SUM_EXP, seed=1)
    actual = _run(engine, formula, operands, Semiring.LOG_SUM_EXP)
    expected = _run(_direct_einsum, formula, operands, Semiring.LOG_SUM_EXP)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

  @parameterized.expand([
      (f"{e_name}_{f_name}_{s_name}", engine, formula, sizes, sr)
      for (e_name, engine), (f_name, formula, sizes), (
          s_name,
          sr,
      ) in itertools.product(_ENGINES, _SEMIRING_FORMULAS, _SEMIRINGS)
  ])
  def test_engine_matches_direct_across_semirings(
      self, _name, engine, formula, sizes, semiring
  ):
    operands = _make_operands(formula, sizes, semiring, seed=2)
    actual = _run(engine, formula, operands, semiring)
    expected = _run(_direct_einsum, formula, operands, semiring)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

  @parameterized.expand(
      [
          (f"{e_name}_{s_name}", engine, sr)
          for (e_name, engine), (s_name, sr) in itertools.product(
              _ENGINES, _LOG_SEMIRINGS
          )
      ]
      + [
          (f"{e_name}_logsumexp", engine, Semiring.LOG_SUM_EXP)
          for e_name, engine in _EXP_MATMUL_ENGINES
      ]
  )
  def test_neg_inf_constraints_match_direct(self, _name, engine, semiring):
    a = jnp.array([[0.0, -jnp.inf, 1.0], [-jnp.inf, -jnp.inf, -jnp.inf]])
    b = jnp.array([[-jnp.inf, 2.0], [3.0, -jnp.inf], [-jnp.inf, 4.0]])
    c = jnp.array([0.5, -jnp.inf])
    actual = _run(engine, "ij,jk,k->ik", (a, b, c), semiring)
    expected = _run(_direct_einsum, "ij,jk,k->ik", (a, b, c), semiring)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

  @parameterized.expand(_ALL_LOG_SUM_EXP_ENGINES)
  def test_neg_inf_grad_is_finite(self, _name, engine):
    a = jnp.array([[0.0, -jnp.inf, 1.0], [2.0, -jnp.inf, 0.5]])
    b = jnp.array([[1.0, 2.0], [3.0, -jnp.inf], [0.5, 4.0]])
    loss = lambda x, y: jnp.sum(
        engine("ij,jk->ik", x, y, semiring=Semiring.LOG_SUM_EXP)
    )
    ref_loss = lambda x, y: jnp.sum(
        _direct_einsum("ij,jk->ik", x, y, semiring=Semiring.LOG_SUM_EXP)
    )
    ga, gb = jax.jit(jax.grad(loss, argnums=(0, 1)))(a, b)
    ref_ga, ref_gb = jax.jit(jax.grad(ref_loss, argnums=(0, 1)))(a, b)
    np.testing.assert_allclose(ga, ref_ga, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gb, ref_gb, rtol=1e-5, atol=1e-5)
    self.assertTrue(bool(jnp.all(jnp.isfinite(ga))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(gb))))

  @parameterized.expand(_ALL_LOG_SUM_EXP_ENGINES)
  def test_jit_and_vmap(self, _name, engine):
    fn = jax.jit(
        jax.vmap(
            lambda x, y: engine(
                "ij,jk->ik", x, y, semiring=Semiring.LOG_SUM_EXP
            )
        )
    )
    x = jnp.array([[[1.0, 2.0], [3.0, 4.0]]])
    y = jnp.array([[[5.0, 6.0], [7.0, 8.0]]])
    expected = jax.vmap(
        lambda a, b: _direct_einsum(
            "ij,jk->ik", a, b, semiring=Semiring.LOG_SUM_EXP
        )
    )(x, y)
    np.testing.assert_allclose(fn(x, y), expected, rtol=1e-5, atol=1e-5)

  def test_exp_matmul_wide_span_and_validation(self):
    # Wide span whose sum exceeds single-sided exp range (~88 f32 / ~709 f64)
    # stays exact thanks to +B doubling and c_k balancing.
    span = 500.0 if jnp.asarray(0.0).dtype == jnp.float64 else 60.0
    a = jnp.array([[0.0, -span], [-span, 0.0]])
    b = jnp.array([[-span, 0.0], [0.0, -span]])
    np.testing.assert_allclose(
        einsum(
            "ij,jk->ik", a, b, semiring=Semiring.LOG_SUM_EXP, exp_matmul=True
        ),
        _direct_einsum("ij,jk->ik", a, b, semiring=Semiring.LOG_SUM_EXP),
        rtol=1e-5,
        atol=1e-5,
    )
    with self.assertRaises(ValueError):
      einsum("ij,jk->ik", a, b, semiring=Semiring.MAX_PLUS, exp_matmul=True)


class TestPlanSequentialAxesAndValidation(unittest.TestCase):

  def test_peels_smallest_axis_first(self):
    # On K4 with sizes [2, 4, 8, 16] and target cd (128), peak tensor is cd;
    # under budget 100, the planner peels smaller axis 'c' (8) over 'd' (16).
    k4_formula = "ab,ac,ad,bc,bd,cd->cd"
    k4_shapes = [(2, 4), (2, 8), (2, 16), (4, 8), (4, 16), (8, 16)]
    self.assertEqual(_plan_sequential_axes(k4_formula, k4_shapes, 200), "")
    self.assertEqual(_plan_sequential_axes(k4_formula, k4_shapes, 100), "c")

  def test_large_shapes_zero_alloc(self):
    shapes = [(1000, 1000, 1000)] * 4
    peeled = _plan_sequential_axes("abc,bcd,cde,ade->ae", shapes, 10**6)
    self.assertEqual(peeled, "abc")

  @parameterized.expand([
      ("identity", "abcd->abcd", [(100, 100, 100, 200)]),
      ("reduce", "abcd->ab", [(100, 100, 100, 200)]),
      ("with_scalar", "abcd,->abcd", [(100, 100, 100, 200), ()]),
  ])
  def test_single_operand_never_peels(self, _name, formula, shapes):
    for broadcast_dot in (False, True):
      peeled = _plan_sequential_axes(
          formula, shapes, 1000, broadcast_dot=broadcast_dot
      )
      self.assertEqual(peeled, "")

  @parameterized.expand([
      ("matmul", "ij,jk->ik", [(100, 100)] * 2, 50_000, "", "i"),
      ("bmm", "bij,bjk->bik", [(10, 100, 100)] * 2, 500_000, "", "bi"),
      ("unary_pre", "abd,bc->c", [(5, 10, 5), (10, 20)], 300, "", ""),
  ])
  def test_broadcast_dot_accounts_for_4d_intermediate(
      self, _name, formula, shapes, budget, expected_matmul, expected_bcast
  ):
    self.assertEqual(
        _plan_sequential_axes(formula, shapes, budget), expected_matmul
    )
    self.assertEqual(
        _plan_sequential_axes(formula, shapes, budget, broadcast_dot=True),
        expected_bcast,
    )

  def test_einsum_wires_broadcast_dot(self):
    x = jnp.ones((4, 4))
    y = jnp.ones((4, 4))
    calls = []

    def spy(*args, **kwargs):
      calls.append(kwargs["broadcast_dot"])
      return _plan_sequential_axes(*args, **kwargs)

    with mock.patch("mbi.einsum._plan_sequential_axes", side_effect=spy):
      einsum("ij,jk->ik", x, y, max_intermediate_gb=1e-6)
      einsum(
          "ij,jk->ik",
          x,
          y,
          semiring=Semiring.LOG_SUM_EXP,
          max_intermediate_gb=1e-6,
      )
      einsum(
          "ij,jk->ik",
          x,
          y,
          semiring=Semiring.LOG_SUM_EXP,
          exp_matmul=True,
          max_intermediate_gb=1e-6,
      )
    self.assertEqual(calls, [False, True, False])

  def test_invalid_formula_raises(self):
    x = jnp.ones((2, 2))
    with self.assertRaises(ValueError):
      _direct_einsum("ab,bc", x, x)
    with self.assertRaises(ValueError):
      _direct_einsum("ab,bc->ac", x)
    with self.assertRaises(ValueError):
      _direct_einsum("->")

  def test_sharded_mesh_fallback_and_validation(self):
    if jax.device_count() == 4:
      mesh = _shard_mesh({"a": 6, "b": 4, "c": 10}, "c")
      self.assertEqual(dict(mesh.shape), {"a": 2, "b": 2})

    operands = _make_operands(
        "ab,bc,cd->ad", {"a": 3, "b": 4, "c": 5, "d": 3}, _MIN_MAX, seed=3
    )
    sharded_fn = functools.partial(einsum, sharded=True)
    expected = _run(_direct_einsum, "ab,bc,cd->ad", operands, _MIN_MAX)
    np.testing.assert_allclose(
        _run(sharded_fn, "ab,bc,cd->ad", operands, _MIN_MAX), expected
    )
    with mock.patch.object(jax, "device_count", return_value=1):
      np.testing.assert_allclose(
          _run(sharded_fn, "ab,bc,cd->ad", operands, _MIN_MAX), expected
      )

    custom = Semiring(
        combine=jnp.add, reduce=jnp.sum, add=lambda x, y: x + y, zero=0.0
    )
    with self.assertRaises(ValueError):
      einsum(
          "ij,jk->ik",
          jnp.ones((2, 2)),
          jnp.ones((2, 2)),
          semiring=custom,
          sharded=True,
      )


if __name__ == "__main__":
  unittest.main(argv=["first-arg-is-ignored"], exit=False)
