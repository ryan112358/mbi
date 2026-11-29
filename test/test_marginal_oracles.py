import doctest
import functools
import itertools
import os
import unittest

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
from parameterized import parameterized

from mbi import marginal_oracles
from mbi.clique_vector import CliqueVector
from mbi.constraint import Constraint
from mbi.domain import Domain
from mbi.einsum import Semiring
from mbi.extensions.message_passing import implicit as ext_implicit
from mbi.extensions.message_passing import shafer_shenoy as ext_shafer_shenoy
from mbi.factor import Factor
from mbi.marginal_oracles import (
    einsum_fused,
    einsum_materialized,
    einsum_semistable,
    einsum_sharded,
    message_passing_hugin,
    message_passing_implicit,
    message_passing_shafer_shenoy,
)

np.random.seed(0)


def _variable_elimination_oracle(
    potentials: CliqueVector, total: float = 1
) -> CliqueVector:
  domain, cliques = potentials.domain, potentials.cliques
  mu = {
      cl: marginal_oracles.variable_elimination(potentials, cl, total)
      for cl in cliques
  }
  return CliqueVector(domain, cliques, mu)


def _calculate_many_oracle(potentials: CliqueVector, total: float = 1):
  return marginal_oracles.calculate_many_marginals(
      potentials, potentials.cliques, total
  )


def _bulk_variable_elimination_oracle(
    potentials: CliqueVector, total: float = 1
):
  return marginal_oracles.bulk_variable_elimination(
      potentials, potentials.cliques, total
  )


_einsum_fused_scanned = functools.partial(
    einsum_fused, max_intermediate_gb=64e-9
)
_einsum_fused_exp_matmul = functools.partial(einsum_fused, exp_matmul=True)
_einsum_fused_exp_matmul_scanned = functools.partial(
    einsum_fused, exp_matmul=True, max_intermediate_gb=64e-9
)
_einsum_sharded_fused = functools.partial(
    einsum_sharded, contraction=_einsum_fused_scanned
)
_einsum_sharded_exp_matmul = functools.partial(
    einsum_sharded, contraction=_einsum_fused_exp_matmul_scanned
)

# Contraction functions for the IMPLICIT schedule.
_SEMIRING_CONTRACTIONS = [
    einsum_materialized,
    einsum_fused,
    _einsum_fused_scanned,
    einsum_sharded,
    _einsum_sharded_fused,
]
_EXP_MATMUL_CONTRACTIONS = [
    _einsum_fused_exp_matmul,
    _einsum_fused_exp_matmul_scanned,
    _einsum_sharded_exp_matmul,
]
_CONTRACTIONS = (
    _SEMIRING_CONTRACTIONS + _EXP_MATMUL_CONTRACTIONS + [einsum_semistable]
)

_IMPLICIT_SEMIRING_ORACLES = [
    functools.partial(message_passing_implicit, contraction=c)
    for c in _SEMIRING_CONTRACTIONS
]
_IMPLICIT_EXP_MATMUL_ORACLES = [
    functools.partial(message_passing_implicit, contraction=c)
    for c in _EXP_MATMUL_CONTRACTIONS
]
_implicit_materialized = functools.partial(
    message_passing_implicit, contraction=einsum_materialized
)
_implicit_fused = functools.partial(
    message_passing_implicit, contraction=einsum_fused
)
_implicit_sharded = functools.partial(
    message_passing_implicit, contraction=einsum_sharded
)
_implicit_constraints_materialized = functools.partial(
    ext_implicit,
    contraction=einsum_materialized,
)
_implicit_constraints_fused = functools.partial(
    ext_implicit,
    contraction=einsum_fused,
)


_ORACLES = [
    marginal_oracles.brute_force_marginals,
    marginal_oracles.einsum_marginals,
    marginal_oracles.message_passing_stable,
    marginal_oracles.message_passing_shafer_shenoy,
    marginal_oracles.message_passing_fast,
    _implicit_materialized,
    _implicit_fused,
    _implicit_sharded,
    message_passing_hugin,
    ext_shafer_shenoy,
    _implicit_constraints_materialized,
    _implicit_constraints_fused,
    _variable_elimination_oracle,
    _calculate_many_oracle,
    _bulk_variable_elimination_oracle,
]

_STABLE_ORACLES = [
    marginal_oracles.brute_force_marginals,
    message_passing_shafer_shenoy,
    ext_shafer_shenoy,
    *_IMPLICIT_SEMIRING_ORACLES,
    *_IMPLICIT_EXP_MATMUL_ORACLES,
]

_DOMAIN = Domain(["a", "b", "c", "d"], [2, 3, 4, 5])

_CLIQUE_SETS = [
    [("a", "b"), ("b", "c"), ("c", "d")],  # tree
    [("a",), ("a", "b"), ("b", "c"), ("a", "c"), ("b", "d")],  # cyclic
    [("a", "b"), ("d", "a")],  # missing c
    [("a", "b", "c", "d")],  # full materialization
    [("d",)],  # singleton
    [("a", "b", "c"), ("c", "b", "a"), ("b", "d")],  # (permuted) duplicates
    [("a", "b"), ("c", "d")],  # disconnected
    [],  # trivial empty set
]

_ALL_CLIQUES = list(
    itertools.chain.from_iterable(
        itertools.combinations(_DOMAIN.attributes, r) for r in range(5)
    )
)

# All three schedules for exhaustive schedule testing.
_SCHEDULES = [
    message_passing_implicit,
    message_passing_hugin,
    message_passing_shafer_shenoy,
]


class TestMarginalOracles(unittest.TestCase):

  @parameterized.expand(itertools.product(_ORACLES, _CLIQUE_SETS))
  def test_shapes(self, oracle, cliques):
    zeros = CliqueVector.zeros(_DOMAIN, cliques)
    marginals = oracle(zeros)
    self.assertEqual(marginals.domain, _DOMAIN)
    self.assertEqual(marginals.cliques, tuple(cliques))
    self.assertEqual(set(zeros.tables.keys()), set(marginals.tables.keys()))
    for cl in cliques:
      self.assertEqual(marginals[cl].domain.attributes, cl)

  @parameterized.expand(itertools.product(_ORACLES, _CLIQUE_SETS, [1, 100]))
  def test_uniform(self, oracle, cliques, total=1):
    zeros = CliqueVector.zeros(_DOMAIN, cliques)
    marginals = oracle(zeros, total)
    for cl in cliques:
      expected = total / _DOMAIN.size(cl)
      np.testing.assert_allclose(
          marginals[cl].datavector(), expected, rtol=1e-5
      )

  @parameterized.expand(itertools.product(_ORACLES, _CLIQUE_SETS))
  def test_matches_brute_force(self, oracle, cliques, total=10):
    theta = CliqueVector.random(_DOMAIN, cliques)
    mu1 = oracle(theta, total)
    mu2 = marginal_oracles.brute_force_marginals(theta, total)
    for cl in cliques:
      np.testing.assert_allclose(
          mu1[cl].datavector(), mu2[cl].datavector(), atol=1e-5
      )

  @parameterized.expand(itertools.product(_CLIQUE_SETS, _ALL_CLIQUES))
  def test_variable_elimination(self, model_cliques, query_clique):
    theta = CliqueVector.random(_DOMAIN, model_cliques)
    ans = marginal_oracles.variable_elimination(theta, query_clique)
    self.assertEqual(ans.domain.attributes, query_clique)

  @parameterized.expand(itertools.product(_CLIQUE_SETS, _ALL_CLIQUES))
  def test_variable_elimination_evidence(self, model_cliques, query_clique):
    theta = CliqueVector.random(_DOMAIN, model_cliques)
    evidence_attr = _DOMAIN.attributes[0]
    evidence_val = 0
    evidence = {evidence_attr: evidence_val}

    if evidence_attr in query_clique:
      with self.assertRaises(ValueError):
        marginal_oracles.variable_elimination(
            theta, query_clique, evidence=evidence
        )
      return

    target_clique_full = tuple(set(query_clique) | set(evidence.keys()))

    ans1 = marginal_oracles.variable_elimination(
        theta, query_clique, evidence=evidence
    )

    ans2_full = marginal_oracles.variable_elimination(theta, target_clique_full)
    ans2 = ans2_full.slice(evidence)

    ans1 = ans1.normalize()
    ans2 = ans2.normalize()

    ans2 = ans2.transpose(ans1.domain.attributes)

    np.testing.assert_allclose(ans1.values, ans2.values, atol=1e-5)
    self.assertEqual(ans1.domain, ans2.domain)

  @parameterized.expand(_STABLE_ORACLES)
  def test_nan_potentials(self, oracle):
    """Test that -inf potentials are handled correctly without NaNs."""
    cliques = [
        ("A", "B", "C"),
        ("A",),
        ("D",),
        ("D", "A"),
        ("D", "A", "C"),
        ("A", "B"),
    ]

    dom = Domain(["A", "B", "C", "D"], [2, 2, 2, 2])
    potentials = CliqueVector.zeros(dom, cliques)

    con = Factor(
        dom.project(["A", "C"]), jnp.array([[0, -np.inf], [-np.inf, 0]])
    )
    potentials = CliqueVector(
        potentials.domain,
        potentials.cliques + (("A", "C"),),
        {**potentials.tables, ("A", "C"): con},
    )

    marginals = oracle(potentials)

    for cl, factor in marginals.tables.items():
      self.assertFalse(
          jnp.isnan(factor.values).any(), f"NaNs found in clique {cl}"
      )
      # With normalize(total=1), we expect sums to be 1.0 (or very close)
      # The domain is A,C correlated perfectly (A=C). A=0,C=1 and A=1,C=0 are impossible.
      # This is a valid graphical model configuration.
      self.assertTrue(
          jnp.allclose(factor.sum().values, 1.0),
          f"Marginal for {cl} does not sum to 1",
      )

  # --- Tests for the composable API ---

  @parameterized.expand(itertools.product(_SCHEDULES, _CLIQUE_SETS))
  def test_schedule_matches_brute_force(self, oracle, cliques, total=10):
    """Every schedule produces identical marginals to brute force."""
    theta = CliqueVector.random(_DOMAIN, cliques)
    mu1 = oracle(theta, total)
    mu2 = marginal_oracles.brute_force_marginals(theta, total)
    for cl in cliques:
      np.testing.assert_allclose(
          mu1[cl].datavector(), mu2[cl].datavector(), atol=1e-5
      )

  @parameterized.expand(itertools.product(_CONTRACTIONS, _CLIQUE_SETS))
  def test_contraction_matches_brute_force(
      self, contraction, cliques, total=10
  ):
    """Every contraction function produces identical marginals to brute force."""
    theta = CliqueVector.random(_DOMAIN, cliques)
    mu1 = message_passing_implicit(theta, total, contraction=contraction)
    mu2 = marginal_oracles.brute_force_marginals(theta, total)
    for cl in cliques:
      np.testing.assert_allclose(
          mu1[cl].datavector(), mu2[cl].datavector(), atol=1e-5
      )

  @parameterized.expand(
      itertools.product(
          [message_passing_hugin, message_passing_shafer_shenoy]
          + _IMPLICIT_SEMIRING_ORACLES,
          _CLIQUE_SETS,
      )
  )
  def test_max_reduction_matches_brute_force(self, oracle, cliques, total=10.0):
    """Max-marginal reduction matches brute-force max-marginals across cliques."""
    theta = CliqueVector.random(_DOMAIN, cliques)
    mu1 = oracle(theta, total, semiring=Semiring.MAX_PLUS)
    mu2 = marginal_oracles.brute_force_marginals(
        theta, total, semiring=Semiring.MAX_PLUS
    )
    self.assertEqual(mu1.domain, _DOMAIN)
    self.assertEqual(mu1.cliques, tuple(cliques))
    np.testing.assert_allclose(mu1.max(), mu2.max(), atol=1e-5)
    for cl in cliques:
      np.testing.assert_allclose(
          mu1[cl].datavector(), mu2[cl].datavector(), atol=1e-5
      )

  @parameterized.expand([einsum_semistable, _einsum_fused_exp_matmul])
  def test_logsumexp_only_contractions_reject_max_plus(self, contraction):
    theta = CliqueVector.random(_DOMAIN, [("a", "b"), ("b", "c")])
    with self.assertRaises(ValueError):
      message_passing_implicit(
          theta, contraction=contraction, semiring=Semiring.MAX_PLUS
      )

  @parameterized.expand(
      itertools.product(
          [
              message_passing_hugin,
              message_passing_shafer_shenoy,
              marginal_oracles.message_passing_fast,
          ]
          + _IMPLICIT_SEMIRING_ORACLES
          + _IMPLICIT_EXP_MATMUL_ORACLES,
          _CLIQUE_SETS,
      )
  )
  def test_unnormalized_log_beliefs_matches_brute_force(self, oracle, cliques):
    """total=None returns unnormalized log-beliefs whose log-Z gradient is p."""
    theta = CliqueVector.random(_DOMAIN, cliques)
    b1 = oracle(theta, None)
    b2 = marginal_oracles.brute_force_marginals(theta, None)
    self.assertEqual(b1.domain, _DOMAIN)
    self.assertEqual(b1.cliques, tuple(cliques))
    for cl in cliques:
      np.testing.assert_allclose(
          b1[cl].datavector(), b2[cl].datavector(), atol=1e-5
      )
    if cliques:
      log_z = lambda t: oracle(t, None).project((), log=True).datavector(False)
      grad_log_z = jax.grad(log_z)(theta)
      p = oracle(theta, 1.0)
      for cl in cliques:
        np.testing.assert_allclose(
            grad_log_z[cl].datavector(), p[cl].datavector(), atol=1e-5
        )

  def test_doctest(self):
    failures, _ = doctest.testmod(marginal_oracles)
    self.assertEqual(failures, 0)

  def test_shard_mesh_multi_attribute(self):
    merged = Domain(["a", "b", "c"], [6, 4, 10])
    dom = Domain(["c"], [10])
    mesh = marginal_oracles._shard_mesh(merged, dom)
    self.assertEqual(dict(mesh.shape), {"a": 2, "b": 2})

  def test_merge_subset_factors(self):
    dom = Domain(["a", "b", "c"], [2, 3, 4])
    factors = [
        Factor.random(dom.project(["a"])),
        Factor.random(dom.project(["a"])),
        Factor.random(dom.project(["b", "a"])),
        Factor.random(dom.project(["a", "b"])),
        Factor.random(dom.project(["b", "c"])),
        Factor(Domain([], []), jnp.array(1.5)),
    ]
    merged = marginal_oracles._merge_subset_factors(factors, dom)
    self.assertEqual(len(merged), 2)
    merged_sets = {frozenset(f.domain.attributes) for f in merged}
    self.assertEqual(
        merged_sets, {frozenset({"a", "b"}), frozenset({"b", "c"})}
    )
    expected = functools.reduce(lambda x, y: x + y, factors)
    actual = functools.reduce(lambda x, y: x + y, merged).transpose(
        expected.domain.attributes
    )
    np.testing.assert_allclose(actual.values, expected.values, atol=1e-5)

  def test_implicit_passes_maximal_non_nested_factors(self):
    # Star hub ("a", "b") with multiple leaf neighbors sharing separator ("a",)
    # plus nested 1-way/2-way potentials.
    dom = Domain(["a", "b", "c", "d", "e"], [2, 3, 2, 2, 2])
    cliques = [
        ("a",),
        ("a", "b"),
        ("b", "a"),
        ("a", "c"),
        ("a", "d"),
        ("a", "e"),
    ]
    theta = CliqueVector.random(dom, cliques)
    seen_domains = []

    def recording_contraction(
        log_factors, target_dom, semiring=Semiring.LOG_SUM_EXP
    ):
      seen_domains.append([frozenset(f.domain.attributes) for f in log_factors])
      return einsum_fused(log_factors, target_dom, semiring=semiring)

    for sr in (Semiring.LOG_SUM_EXP, Semiring.MAX_PLUS):
      seen_domains.clear()
      actual = message_passing_implicit(
          theta, 10.0, contraction=recording_contraction, semiring=sr
      )
      expected = marginal_oracles.brute_force_marginals(
          theta, 10.0, semiring=sr
      )
      for cl in cliques:
        np.testing.assert_allclose(
            actual[cl].datavector(), expected[cl].datavector(), atol=1e-5
        )
      for domains in seen_domains:
        for i, d1 in enumerate(domains):
          for j, d2 in enumerate(domains):
            if i != j:
              self.assertFalse(d1 <= d2, f"Nested factors passed: {domains}")


class TestDefaultOracle(unittest.TestCase):

  def test_cpu_returns_shafer_shenoy(self):
    oracle = marginal_oracles.default_oracle(backend="cpu")
    self.assertIs(oracle, message_passing_shafer_shenoy)

  def test_gpu_small_returns_shafer_shenoy(self):
    cliques = (("a", "b"), ("b", "c"), ("c", "d"))
    oracle = marginal_oracles.default_oracle(cliques, _DOMAIN, backend="gpu")
    self.assertIs(oracle, message_passing_shafer_shenoy)

  def test_gpu_moderate_returns_shafer_shenoy(self):
    """1M clique no longer triggers implicit (old threshold)."""
    domain = Domain(["a", "b", "c"], [100, 100, 100])
    cliques = (("a", "b", "c"),)
    oracle = marginal_oracles.default_oracle(cliques, domain, backend="gpu")
    self.assertIs(oracle, message_passing_shafer_shenoy)

  def test_gpu_huge_few_nodes_returns_implicit(self):
    """Huge SCs (>50M) with few JT nodes -> implicit (data movement)."""
    # 3 attrs with card ~370 each -> single 3-way clique ~ 50.6M entries.
    domain = Domain(["a", "b", "c"], [370, 370, 370])
    cliques = (("a", "b", "c"),)
    oracle = marginal_oracles.default_oracle(cliques, domain, backend="gpu")
    self.assertIs(oracle, message_passing_implicit)

  def test_gpu_huge_many_nodes_returns_shafer_shenoy(self):
    """Huge SCs but many JT nodes -> SS (kernel fusion advantage)."""
    # 40 attrs in a chain, card=100 each, bw=2 -> max SC=1M, 39 nodes.
    attrs = [f"x{i}" for i in range(40)]
    domain = Domain(attrs, [100] * 40)
    cliques = tuple((attrs[i], attrs[i + 1], attrs[i + 2]) for i in range(38))
    oracle = marginal_oracles.default_oracle(cliques, domain, backend="gpu")
    # Max SC = 100^3 = 1M < 50M, many nodes -> SS.
    self.assertIs(oracle, message_passing_shafer_shenoy)

  def test_gpu_no_cliques_returns_shafer_shenoy(self):
    oracle = marginal_oracles.default_oracle(backend="gpu")
    self.assertIs(oracle, message_passing_shafer_shenoy)

  @parameterized.expand([(cs,) for cs in _CLIQUE_SETS])
  def test_correctness(self, cliques):
    """default_oracle produces correct marginals."""
    if not cliques:
      return
    oracle = marginal_oracles.default_oracle(cliques, _DOMAIN)
    theta = CliqueVector.random(_DOMAIN, cliques)
    mu1 = oracle(theta, 1.0)
    mu2 = marginal_oracles.brute_force_marginals(theta, 1.0)
    for cl in cliques:
      np.testing.assert_allclose(
          mu1[cl].datavector(), mu2[cl].datavector(), atol=1e-5
      )


# --- Constraint-aware oracle tests ---

_CDOMAIN = Domain(["A", "Ap", "B", "C"], [6, 3, 4, 5])

_CONSTRAINT_CONFIGS = [
    # Single constraint.
    (
        Constraint(
            Domain(["A", "Ap"], [6, 3]), mapping=np.array([0, 0, 1, 1, 2, 2])
        ),
    ),
    # Uneven grouping.
    (
        Constraint(
            Domain(["A", "Ap"], [6, 3]), mapping=np.array([0, 1, 2, 2, 2, 2])
        ),
    ),
]

_CONSTRAINED_CLIQUE_SETS = [
    [("A", "B"), ("Ap", "C")],
    [("A",), ("Ap",), ("B", "C")],
    [("A", "B"), ("A",), ("Ap", "C")],
    [("A", "B"), ("Ap", "C"), ("B",)],
    [("A", "Ap"), ("B", "C")],
    [("A", "Ap", "B"), ("Ap", "C")],
]

_CONSTRAINED_ORACLES = [
    ext_shafer_shenoy,
    functools.partial(ext_implicit, contraction=einsum_materialized),
    functools.partial(ext_implicit, contraction=einsum_fused),
]

# Baseline oracles that accept constraints= and fold them as -inf potentials.
_FOLDING_ORACLES = [
    message_passing_shafer_shenoy,
    message_passing_hugin,
    _implicit_sharded,
]


def _fold_baseline(potentials, total, constraints):
  """Brute-force baseline with constraints folded as -inf potentials."""
  cliques = list(potentials.cliques)
  arrays = dict(potentials.tables)
  for c in constraints:
    cl = potentials.domain.canonical(c.clique)
    pot = c.potential.transpose(cl)
    if cl in arrays:
      arrays[cl] = arrays[cl] + pot
    else:
      arrays[cl] = pot
      cliques.append(cl)
  folded = CliqueVector(potentials.domain, cliques, arrays)
  return marginal_oracles.brute_force_marginals(folded, total)


class TestConstrainedOracles(unittest.TestCase):

  @parameterized.expand(
      itertools.product(
          _CONSTRAINED_ORACLES, _CONSTRAINED_CLIQUE_SETS, _CONSTRAINT_CONFIGS
      )
  )
  def test_matches_brute_force(self, oracle, cliques, constraints):
    """Constrained oracle matches brute-force with folded -inf baseline."""
    theta = CliqueVector.random(_CDOMAIN, cliques)
    mu = oracle(theta, 10.0, constraints=constraints)
    baseline = _fold_baseline(theta, 10.0, constraints)
    for cl in cliques:
      np.testing.assert_allclose(
          mu[cl].datavector(),
          baseline[cl].datavector(),
          atol=1e-4,
          err_msg=f"{oracle}, {cl}",
      )

  @parameterized.expand(
      itertools.product(
          _CONSTRAINED_ORACLES, _CONSTRAINED_CLIQUE_SETS, _CONSTRAINT_CONFIGS
      )
  )
  def test_sums_to_total(self, oracle, cliques, constraints):
    """Constrained marginals sum to the requested total."""
    theta = CliqueVector.random(_CDOMAIN, cliques)
    mu = oracle(theta, 10.0, constraints=constraints)
    for cl in cliques:
      np.testing.assert_allclose(mu[cl].datavector().sum(), 10.0, atol=1e-4)

  @parameterized.expand(
      itertools.product(
          _CONSTRAINED_ORACLES, _CONSTRAINED_CLIQUE_SETS, _CONSTRAINT_CONFIGS
      )
  )
  def test_no_nans(self, oracle, cliques, constraints):
    """Constrained marginals contain no NaNs."""
    theta = CliqueVector.random(_CDOMAIN, cliques)
    mu = oracle(theta, 10.0, constraints=constraints)
    for cl in cliques:
      self.assertFalse(jnp.isnan(mu[cl].values).any(), f"NaN in {cl}")

  @parameterized.expand(
      itertools.product(
          _FOLDING_ORACLES, _CONSTRAINED_CLIQUE_SETS, _CONSTRAINT_CONFIGS
      )
  )
  def test_folding_matches_brute_force(self, oracle, cliques, constraints):
    """Core oracles with folded constraints match brute-force baseline."""
    theta = CliqueVector.random(_CDOMAIN, cliques)
    mu = oracle(theta, 10.0, constraints=constraints)
    baseline = _fold_baseline(theta, 10.0, constraints)
    for cl in cliques:
      np.testing.assert_allclose(
          mu[cl].datavector(),
          baseline[cl].datavector(),
          atol=1e-4,
          err_msg=f"{oracle}, {cl}",
      )

  @parameterized.expand(
      itertools.product(
          _CONSTRAINED_ORACLES, _CONSTRAINED_CLIQUE_SETS, _CONSTRAINT_CONFIGS
      )
  )
  def test_constraints_satisfied(self, oracle, cliques, constraints):
    """Invalid entries in the constraint marginal are zero."""
    theta = CliqueVector.random(_CDOMAIN, cliques)
    mu = oracle(theta, 10.0, constraints=constraints)
    for c in constraints:
      fine, coarse = c.domain.attributes
      # Build the expected mask from the constraint.
      expected_zero = np.ones(c.domain.shape, dtype=bool)
      for a in range(c.domain.shape[0]):
        expected_zero[a, c.mapping[a]] = False
      # Check every user clique that contains fine or coarse.
      for cl in cliques:
        vals = mu[cl].datavector()
        if fine in cl and coarse in cl:
          # Joint over both: invalid cells must be zero.
          joint = mu[cl].project((fine, coarse))
          np.testing.assert_allclose(
              joint.values[expected_zero],
              0.0,
              atol=1e-5,
              err_msg=f"constraint violated in clique {cl}",
          )
        # All marginals should be non-negative.
        self.assertTrue((vals >= -1e-6).all(), f"negative in {cl}")

  @parameterized.expand(_FOLDING_ORACLES)
  def test_max_reduction_with_constraints(self, oracle):
    """Max-marginal reduction respects structural constraints."""
    cliques = [("A", "B"), ("Ap", "C")]
    constraints = _CONSTRAINT_CONFIGS[0]
    theta = CliqueVector.random(_CDOMAIN, cliques)
    mu = oracle(theta, 5.0, constraints=constraints, semiring=Semiring.MAX_PLUS)
    folded_cliques = list(theta.cliques)
    arrays = dict(theta.tables)
    for c in constraints:
      cl = theta.domain.canonical(c.clique)
      pot = c.potential.transpose(cl)
      arrays[cl] = arrays[cl] + pot if cl in arrays else pot
      if cl not in folded_cliques:
        folded_cliques.append(cl)
    folded = CliqueVector(theta.domain, folded_cliques, arrays)
    baseline = marginal_oracles.brute_force_marginals(
        folded, 5.0, semiring=Semiring.MAX_PLUS
    )
    for cl in cliques:
      np.testing.assert_allclose(
          mu[cl].datavector(), baseline[cl].datavector(), atol=1e-4
      )
