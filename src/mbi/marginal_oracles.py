"""Marginal oracles for computing marginals from graphical model potentials.

This module provides marginal oracles that compute marginals from the
log-space potentials of a discrete graphical model.  Three junction tree
schedules are available:

- ``message_passing_implicit``: Implicit-factor message passing backed by
  ``mbi.einsum``.
- ``message_passing_hugin``: Classic HUGIN algorithm with belief subtraction.
- ``message_passing_shafer_shenoy``: Shafer-Shenoy algorithm with neighbor collection.

Use ``default_oracle()`` to automatically select the best oracle for your
hardware and clique structure::

    oracle = marginal_oracles.default_oracle(cliques=cliques, domain=domain)
    marginals = oracle(potentials)
"""

import collections
from collections.abc import Sequence
import concurrent.futures
import functools
import itertools
import math
import string
from typing import Protocol
import warnings

import jax
import jax.numpy as jnp
import networkx as nx

from . import einsum, junction_tree
from ._future import RobustFuture
from .clique_utils import Clique, clique_mapping, maximal_subset
from .clique_vector import CliqueVector
from .constraint import Constraint, fold_constraints
from .domain import Attribute, Domain
from .einsum import Semiring
from .factor import Factor

_EINSUM_LETTERS = list(string.ascii_lowercase) + list(string.ascii_uppercase)

_COMPILE_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2)


class MarginalOracle(Protocol):
  """Callable signature for stateless marginal oracle functions.

  A marginal oracle consumes log-space potentials of a graphical model
  and returns its marginals over the same set of cliques.  Different
  oracles may have different time/space complexities and numerical
  stabilities.

  Available oracles:

  - ``message_passing_implicit``: Implicit-factor message passing (configurable).
  - ``message_passing_hugin``: Classic HUGIN algorithm with belief subtraction.
  - ``message_passing_shafer_shenoy``: Shafer-Shenoy algorithm with neighbor collection.
  - ``brute_force_marginals``: Materializes the full joint distribution.
  - ``einsum_marginals``: Direct einsum (not recommended for large models).
  """

  def __call__(
      self,
      potentials: CliqueVector,
      total: jax.Array | float | None = 1.0,
      *,
      constraints: Sequence[Constraint] = (),
      semiring: Semiring = Semiring.LOG_SUM_EXP,
  ) -> CliqueVector:
    """Compute marginals from potentials.

    Args:
        potentials: Potentials of a graphical model.
        total: Normalization constant, or ``None`` to return unnormalized
            log-space beliefs. Defaults to 1.0.
        constraints: Structural constraints. Oracles that support
            constraints fold them into the potentials or handle
            them natively; unsupported oracles raise ValueError.
        semiring: Log-space semiring, either ``Semiring.LOG_SUM_EXP`` (default)
            for standard marginal inference or ``Semiring.MAX_PLUS`` for
            max-marginals in log space (scaled by ``total``).

    Returns:
        Marginals as a CliqueVector.
    """


def contract(
    factors: Sequence[Factor],
    domain: Domain,
    semiring: Semiring = Semiring.LOG_SUM_EXP,
    *,
    max_intermediate_gb: float | None = 1.0,
    exp_matmul: bool = False,
    sharded: bool = False,
) -> Factor:
  """Contracts log-space Factors onto domain via ``mbi.einsum.einsum``.

  Args:
      factors: Input log-space Factors to contract.
      domain: Target Domain of the output Factor.
      semiring: Semiring for combining and reducing factors.
      max_intermediate_gb: Optional GB budget per intermediate tensor.
      exp_matmul: If True, accelerate contractions via balanced exp matmuls.
      sharded: If True, shard contractions across all JAX devices.
  """
  attrs = sorted(set.union(*(set(f.domain) for f in factors), set(domain)))
  mapping = dict(zip(attrs, _EINSUM_LETTERS))

  def _convert(d: Domain) -> str:
    return "".join(mapping[a] for a in d.attributes)

  in_subscripts = ",".join(_convert(f.domain) for f in factors)
  formula = f"{in_subscripts}->{_convert(domain)}"
  values = einsum.einsum(
      formula,
      *[f.values for f in factors],
      semiring=semiring,
      optimize="auto",
      precision=jax.lax.Precision.HIGHEST,
      max_intermediate_gb=max_intermediate_gb,
      exp_matmul=exp_matmul,
      sharded=sharded,
  )
  return Factor(domain, values)


def _finalize_beliefs(
    beliefs: CliqueVector | Factor,
    cliques: Sequence[Clique],
    total: jax.Array | float | None,
    semiring: Semiring = Semiring.LOG_SUM_EXP,
) -> CliqueVector:
  # Project maximal-clique beliefs onto the target cliques and convert from
  # log space to the requested marginal or max-marginal scale.
  tables = {
      cl: beliefs.project(cl, reduction_fn=semiring.reduce) for cl in cliques
  }
  beliefs = CliqueVector(beliefs.domain, cliques, tables)
  if total is None:
    return beliefs
  if semiring == Semiring.MAX_PLUS:
    return beliefs * total
  if semiring == Semiring.LOG_SUM_EXP:
    return beliefs.normalize(total, log=True).exp()
  raise ValueError(f"Unsupported semiring for normalized beliefs: {semiring}.")


@jax.jit(static_argnames=["jtree", "semiring"])
def message_passing_hugin(
    potentials: CliqueVector,
    total: jax.Array | float | None = 1.0,
    jtree: nx.Graph | None = None,
    *,
    constraints: Sequence[Constraint] = (),
    semiring: Semiring = Semiring.LOG_SUM_EXP,
) -> CliqueVector:
  """HUGIN message passing with belief subtraction.

  Expands potentials to super-cliques and uses belief subtraction for
  message computation.  Unstable when potentials contain ``-inf``.

  Args:
      potentials: Potentials of a graphical model.
      total: Normalization constant.
      jtree: Pre-computed junction tree (optional).
      constraints: Structural constraints folded into potentials before
          inference.
      semiring: Either ``Semiring.LOG_SUM_EXP`` (default) or ``Semiring.MAX_PLUS``.
  """
  if constraints:
    warnings.warn(
        "HUGIN uses belief subtraction which is unstable with -inf"
        " potentials introduced by constraints. Consider using"
        " message_passing_shafer_shenoy instead.",
        stacklevel=2,
    )
  input_cliques = potentials.cliques
  potentials = fold_constraints(potentials, constraints)
  if not potentials.cliques:
    return CliqueVector(potentials.domain, [], {})

  domain, cliques = potentials.domain, potentials.cliques

  if jtree is None:
    jtree = junction_tree.make_junction_tree(domain, cliques, connected=True)[0]
  message_order = junction_tree.message_passing_order(jtree)
  maximal_cliques = junction_tree.maximal_cliques(jtree)

  clique_mapping(maximal_cliques, cliques, domain=domain)
  beliefs = potentials.expand(maximal_cliques)

  messages = {}
  for i, j in message_order:
    sep = beliefs[i].domain.invert(tuple(set(i) & set(j)))
    if (j, i) in messages:
      tau = beliefs[i] - messages[(j, i)]
    else:
      tau = beliefs[i]
    messages[(i, j)] = tau.aggregate(semiring.reduce, sep)
    beliefs[j] = beliefs[j] + messages[(i, j)]

  return _finalize_beliefs(beliefs, input_cliques, total, semiring)


@jax.jit(static_argnames=["jtree", "semiring"])
def message_passing_shafer_shenoy(
    potentials: CliqueVector,
    total: jax.Array | float | None = 1.0,
    jtree: nx.Graph | None = None,
    *,
    constraints: Sequence[Constraint] = (),
    semiring: Semiring = Semiring.LOG_SUM_EXP,
) -> CliqueVector:
  """Shafer-Shenoy message passing with neighbor collection.

  Expands potentials to super-cliques and collects messages from all
  neighbors except the target.  More stable than HUGIN for ``-inf``
  potentials.

  Args:
      potentials: Potentials of a graphical model.
      total: Normalization constant.
      jtree: Pre-computed junction tree (optional).
      constraints: Structural constraints folded into potentials before
          inference.
      semiring: Either ``Semiring.LOG_SUM_EXP`` (default) or ``Semiring.MAX_PLUS``.
  """
  input_cliques = potentials.cliques
  potentials = fold_constraints(potentials, constraints)
  if not potentials.cliques:
    return CliqueVector(potentials.domain, [], {})

  domain, cliques = potentials.domain, potentials.cliques

  if jtree is None:
    jtree = junction_tree.make_junction_tree(domain, cliques, connected=True)[0]
  message_order = junction_tree.message_passing_order(jtree)
  maximal_cliques = junction_tree.maximal_cliques(jtree)

  initial_beliefs = potentials.expand(maximal_cliques)

  messages = {}
  neighbors = {cl: list(jtree.neighbors(cl)) for cl in maximal_cliques}

  for i, j in message_order:
    tau = initial_beliefs[i]
    for k in neighbors[i]:
      if k == j:
        continue
      tau = tau + messages[(k, i)]

    sep = tau.domain.invert(tuple(set(i) & set(j)))
    messages[(i, j)] = tau.aggregate(semiring.reduce, sep)

  beliefs = {}
  for cl in maximal_cliques:
    b = initial_beliefs[cl]
    for k in neighbors[cl]:
      b = b + messages[(k, cl)]
    beliefs[cl] = b

  beliefs = CliqueVector(potentials.domain, maximal_cliques, beliefs)
  return _finalize_beliefs(beliefs, input_cliques, total, semiring)


def _merge_subset_factors(
    factors: Sequence[Factor], domain: Domain
) -> list[Factor]:
  # Collapse duplicate and strict-subset log-factors onto their maximal
  # domains so contractions see fewer operands without enlarging any table.
  if len(factors) <= 1:
    return list(factors)
  by_attrs: dict[frozenset[Attribute], Factor] = {}
  for f in factors:
    key = frozenset(f.domain.attributes)
    by_attrs[key] = by_attrs[key] + f if key in by_attrs else f
  unique = list(by_attrs.values())
  cliques = [f.domain.attributes for f in unique]
  maximal = maximal_subset(cliques)
  if len(maximal) == len(unique):
    return unique
  mapping = clique_mapping(maximal, cliques, domain=domain)
  merged: dict[Clique, Factor] = {}
  for f in sorted(unique, key=lambda f: len(f.domain), reverse=True):
    target = mapping[f.domain.attributes]
    merged[target] = merged[target] + f if target in merged else f
  return list(merged.values())


def _implicit_messages(
    potentials: CliqueVector,
    jtree: nx.Graph | None,
    semiring: Semiring,
    max_intermediate_gb: float | None,
    exp_matmul: bool,
    sharded: bool,
) -> tuple[
    dict[tuple[Clique, Clique], Factor],
    dict[Clique, list[Factor]],
    list[Clique],
    dict[Clique, list[Clique]],
]:
  # Compute directed junction-tree separator messages without materializing
  # super-clique tables, returning the grouped potentials for belief recovery.
  domain, cliques = potentials.active_domain, potentials.cliques
  if jtree is None:
    jtree = junction_tree.make_junction_tree(domain, cliques, connected=True)[0]
  message_order = junction_tree.message_passing_order(jtree)
  maximal_cliques = junction_tree.maximal_cliques(jtree)

  mapping = clique_mapping(maximal_cliques, cliques, domain=domain)
  inverse_mapping: dict[Clique, list[Clique]] = collections.defaultdict(list)
  incoming_messages: dict[
      tuple[Clique, Clique], list[tuple[Clique, Clique]]
  ] = collections.defaultdict(list)
  potential_mapping: dict[Clique, list[Factor]] = collections.defaultdict(list)

  for cl in cliques:
    potential_mapping[mapping[cl]].append(potentials[cl])
    inverse_mapping[mapping[cl]].append(cl)

  for cl in maximal_cliques:
    potential_mapping[cl] = _merge_subset_factors(potential_mapping[cl], domain)

  for i, msg in enumerate(message_order):
    for j in range(i):
      msg2 = message_order[j]
      if msg[0] == msg2[1] and msg[1] != msg2[0]:
        incoming_messages[msg].append(msg2)

  contract_fn = functools.partial(
      contract,
      semiring=semiring,
      max_intermediate_gb=max_intermediate_gb,
      exp_matmul=exp_matmul,
      sharded=sharded,
  )

  messages: dict[tuple[Clique, Clique], Factor] = {}
  for i, j in message_order:
    shared = domain.project([a for a in i if a in j])
    input_potentials = potential_mapping[i]
    input_messages = [messages[key] for key in incoming_messages[(i, j)]]
    inputs = _merge_subset_factors(input_potentials + input_messages, domain)

    for attr in shared.attributes:
      if not any(attr in inp.domain.attributes for inp in inputs):
        inputs.append(Factor.zeros(domain.project([attr])))

    messages[(i, j)] = contract_fn(inputs, shared)

  return messages, potential_mapping, maximal_cliques, inverse_mapping


@jax.jit(
    static_argnames=[
        "jtree",
        "semiring",
        "max_intermediate_gb",
        "exp_matmul",
        "sharded",
    ]
)
def compute_messages(
    potentials: CliqueVector,
    jtree: nx.Graph | None = None,
    *,
    constraints: Sequence[Constraint] = (),
    semiring: Semiring = Semiring.LOG_SUM_EXP,
    max_intermediate_gb: float | None = 1.0,
    exp_matmul: bool = False,
    sharded: bool = False,
) -> dict[tuple[Clique, Clique], Factor]:
  """Computes directed junction-tree separator messages via implicit contraction.

  Args:
      potentials: Potentials of a graphical model.
      jtree: Pre-computed junction tree (optional).
      constraints: Structural constraints folded into potentials before
          inference.
      semiring: Either ``Semiring.LOG_SUM_EXP`` (default) or ``Semiring.MAX_PLUS``.
      max_intermediate_gb: Optional GB budget per intermediate tensor.
      exp_matmul: If True, accelerate contractions via balanced exp matmuls.
      sharded: If True, shard contractions across all JAX devices.
  """
  potentials = fold_constraints(potentials, constraints)
  if not potentials.cliques:
    return {}
  messages, _, _, _ = _implicit_messages(
      potentials, jtree, semiring, max_intermediate_gb, exp_matmul, sharded
  )
  return messages


@jax.jit(
    static_argnames=[
        "jtree",
        "semiring",
        "max_intermediate_gb",
        "exp_matmul",
        "sharded",
    ]
)
def message_passing_implicit(
    potentials: CliqueVector,
    total: jax.Array | float | None = 1.0,
    jtree: nx.Graph | None = None,
    *,
    constraints: Sequence[Constraint] = (),
    semiring: Semiring = Semiring.LOG_SUM_EXP,
    max_intermediate_gb: float | None = 1.0,
    exp_matmul: bool = False,
    sharded: bool = False,
) -> CliqueVector:
  """Implicit-factor message passing backed by ``mbi.einsum``.

  Keeps potentials in their original factored form and contracts messages
  via ``mbi.einsum.einsum`` without materializing super-clique tables.

  Args:
      potentials: Potentials of a graphical model.
      total: Normalization constant.
      jtree: Pre-computed junction tree (optional).
      constraints: Structural constraints folded into potentials before
          inference.
      semiring: Either ``Semiring.LOG_SUM_EXP`` (default) or ``Semiring.MAX_PLUS``.
      max_intermediate_gb: Optional GB budget per intermediate tensor.
      exp_matmul: If True, accelerate contractions via balanced exp matmuls.
      sharded: If True, shard contractions across all JAX devices.
  """
  input_cliques = potentials.cliques
  potentials = fold_constraints(potentials, constraints)
  if not potentials.cliques:
    return CliqueVector(potentials.domain, [], {})

  domain = potentials.active_domain
  messages, potential_mapping, maximal_cliques, inverse_mapping = (
      _implicit_messages(
          potentials, jtree, semiring, max_intermediate_gb, exp_matmul, sharded
      )
  )
  contract_fn = functools.partial(
      contract,
      semiring=semiring,
      max_intermediate_gb=max_intermediate_gb,
      exp_matmul=exp_matmul,
      sharded=sharded,
  )

  beliefs = {}
  for cl in maximal_cliques:
    input_potentials = potential_mapping[cl]
    input_messages = [val for key, val in messages.items() if key[1] == cl]
    inputs = _merge_subset_factors(input_potentials + input_messages, domain)
    for cl2 in inverse_mapping[cl]:
      if cl2 in input_cliques:
        beliefs[cl2] = contract_fn(inputs, domain.project(cl2))

  beliefs = CliqueVector(potentials.domain, input_cliques, beliefs)
  if total is None and semiring == Semiring.LOG_SUM_EXP:
    unused = potentials.domain.invert(domain.attributes)
    beliefs = beliefs + sum(math.log(potentials.domain[a]) for a in unused)
  return _finalize_beliefs(beliefs, input_cliques, total, semiring)


# Backward-compatible alias.
message_passing_stable = message_passing_hugin


_message_passing_sharded = functools.partial(
    message_passing_implicit, sharded=True
)


def default_oracle(
    cliques: Sequence[Clique] | None = None,
    domain: Domain | None = None,
    backend: str | None = None,
    has_constraints: bool = True,
) -> MarginalOracle:
  """Select the recommended marginal oracle for the given backend and graph.

  Routes large factored graphs to ``message_passing_implicit`` (sharded when
  multiple JAX devices are available), and small or dense graphs to
  ``message_passing_shafer_shenoy`` or ``message_passing_hugin``.

  Args:
      cliques: Cliques of the graphical model.
      domain: Domain of the graphical model.
      backend: JAX backend string ('cpu', 'gpu', 'tpu'), or None for default.
      has_constraints: Whether potentials may contain ``-inf`` entries.

  Returns:
      A callable satisfying the ``MarginalOracle`` protocol.

  Example::

      oracle = default_oracle(cliques=model.cliques, domain=model.domain)
      marginals = oracle(potentials)
  """
  if backend is None:
    backend = jax.default_backend()

  if cliques and domain is not None:
    jtree = junction_tree.make_junction_tree(domain, cliques)[0]
    max_cliques = junction_tree.maximal_cliques(jtree)
    sc_sizes = [domain.size(cl) for cl in max_cliques]
    input_sizes = [domain.size(cl) for cl in cliques]
    total_cells = sum(sc_sizes)
    max_size = max(sc_sizes, default=0)
    # Require >= 2x super-clique expansion so dense graphs stay on explicit BP.
    is_factored = total_cells >= 2 * sum(input_sizes)

    if jax.device_count() > 1 and is_factored and max_size >= 10_000_000:
      return _message_passing_sharded

    if is_factored and (
        total_cells >= 100_000_000
        or (backend == "cpu" and max_size >= 10_000_000)
    ):
      return message_passing_implicit

  if has_constraints:
    return message_passing_shafer_shenoy
  return message_passing_hugin


def brute_force_marginals(
    potentials: CliqueVector,
    total: jax.Array | float | None = 1,
    *,
    constraints: Sequence[Constraint] = (),
    semiring: Semiring = Semiring.LOG_SUM_EXP,
) -> CliqueVector:
  """Compute marginals from (log-space) potentials by materializing the full joint distribution.

  Args:
      potentials: Potentials of a graphical model.
      total: Normalization constant.
      constraints: Structural constraints folded into potentials as
          ``-inf``/``0`` factors before inference.
      semiring: Either ``Semiring.LOG_SUM_EXP`` (default) or ``Semiring.MAX_PLUS``.
  """
  input_cliques = potentials.cliques
  potentials = fold_constraints(potentials, constraints)
  if not potentials.cliques:
    return CliqueVector(potentials.domain, [], {})

  joint = sum(potentials.tables.values(), Factor.zeros(potentials.domain))
  return _finalize_beliefs(joint, input_cliques, total, semiring)


def einsum_marginals(
    potentials: CliqueVector,
    total: jax.Array | float = 1,
    *,
    constraints: Sequence[Constraint] = (),
) -> CliqueVector:
  """Compute marginals from (log-space) potentials by using einsum.

  This is a "brute-force" approach and is not recommended in practice.

  Args:
      potentials: Potentials of a graphical model.
      total: Normalization constant.
      constraints: Structural constraints. Raises ValueError if non-empty.
  """
  if constraints:
    raise ValueError(
        "einsum_marginals does not support constraints. Use"
        " message_passing_shafer_shenoy or"
        " extensions.message_passing.shafer_shenoy."
    )
  # not strictly necessary, but consistent
  if len(potentials.cliques) == 0:
    return CliqueVector(potentials.domain, [], {})

  inputs = list(potentials.tables.values())
  return CliqueVector(
      potentials.domain,
      potentials.cliques,
      {
          cl: (
              contract(inputs, potentials[cl].domain)
              .normalize(total, log=True)
              .exp()
          )
          for cl in potentials.cliques
      },
  )


@jax.jit(static_argnames=("clique",))
def variable_elimination(
    potentials: CliqueVector,
    clique: tuple[str, ...],
    total: float = 1.0,
    evidence: dict[Attribute, int | jax.Array] | None = None,
    *,
    constraints: Sequence[Constraint] = (),
) -> Factor:
  """Compute an out-of-model/unsupported marginal from the potentials.

  Args:
      potentials: The (log-space) potentials of a Graphical Model.
      clique: The subset of attributes whose marginal you want.
      total: The normalization factor.
      evidence: Mapping from attribute names to observed scalar int values.
      constraints: Structural constraints folded into potentials as
          ``-inf``/``0`` factors before inference.

  Returns:
      The marginal defined over the domain of the input clique, where
      each entry is non-negative and sums to the input total.
  """
  potentials = fold_constraints(potentials, constraints)
  clique = tuple(clique)
  evidence_dict = evidence if evidence is not None else {}
  if set(clique) & set(evidence_dict.keys()):
    raise ValueError("Evidence attributes cannot be in the query clique.")

  k = len(potentials.cliques)
  psi = dict(zip(range(k), potentials.tables.values()))

  if evidence_dict:
    for i in list(psi.keys()):
      psi[i] = psi[i].slice(evidence_dict)

  domain = potentials.active_domain.marginalize(list(evidence_dict.keys()))
  cliques = [psi[i].domain.attributes for i in psi] + [clique]
  elim = domain.invert(clique)
  elim_order, _ = junction_tree.greedy_order(domain, cliques, elim=elim)

  for z in elim_order:
    psi2 = [psi.pop(i) for i in list(psi.keys()) if z in psi[i].domain]
    psi[k] = sum(psi2, Factor.zeros(Domain([], []))).logsumexp([z])
    k += 1

  newdom = potentials.domain.project(clique)
  zero = Factor(Domain([], []), jnp.asarray(0.0))
  unnormalized = sum(psi.values(), start=zero).expand(newdom)
  return unnormalized.normalize(total, log=True).exp().project(clique)


def precompile_bulk_variable_elimination(
    domain: Domain,
    potential_cliques: Sequence[Clique],
    marginal_queries: Sequence[Clique],
    *,
    constraints: Sequence[Constraint] = (),
) -> concurrent.futures.Future:
  """Warm the JIT cache for ``bulk_variable_elimination`` asynchronously.

  Fire and forget. Only requires domain and clique structure.

  Args:
    domain: The Domain of the graphical model.
    potential_cliques: The cliques that potentials are defined over.
    marginal_queries: A list of cliques to obtain marginals for.
    constraints: Structural constraints.
  """
  abstract_potentials = CliqueVector.abstract(domain, potential_cliques)
  abstract_constraints = jax.eval_shape(lambda x: x, tuple(constraints))

  jitted = jax.jit(variable_elimination, static_argnames=("clique",))

  def _compile_all():
    for query in marginal_queries:
      jitted.lower(
          abstract_potentials,
          query,
          total=1.0,
          constraints=abstract_constraints,
      ).compile()

  return RobustFuture(_COMPILE_POOL.submit(_compile_all))


def bulk_variable_elimination(
    potentials: CliqueVector,
    marginal_queries: Sequence[Clique],
    total: float = 1.0,
    *,
    constraints: Sequence[Constraint] = (),
) -> CliqueVector:
  """Compute the marginals of the graphical model with the given potentials.

  Unlike other marginal oracles, which only compute marginals for cliques
  in the potentials vector, this function can compute arbitrary marginals
  from an arbitrary model. Both runtime and compilation time can be expensive
  when there are a large number of marginal queries. This function compiles
  and runs variable_elimination for one query at a time, using parallelism
  and asyncronous computation do do the compilation in the background, while
  running variable_eliminatoin sequentially one query at a time.

  Args:
    potentials: The (log-space) potentials of a Graphical Model.
    marginal_queries: A list of cliques to obtain marginals for.
    total: The normalization factor.
    constraints: Structural constraints folded into potentials as
        ``-inf``/``0`` factors before inference.

  Returns:
    A CliqueVector with the marginals computed over the specified cliques.
  """
  constraints = tuple(constraints)
  jitted = jax.jit(variable_elimination, static_argnames=("clique",))

  def _evaluate(query):
    return query, jitted(
        potentials, query, total=total, constraints=constraints
    )

  futures = [_COMPILE_POOL.submit(_evaluate, cl) for cl in marginal_queries]
  results: dict[tuple[int | str, ...], Factor] = {}
  for future in concurrent.futures.as_completed(futures):
    query, result = future.result()
    results[query] = result

  out_domain = fold_constraints(potentials, constraints).domain
  return CliqueVector(out_domain, marginal_queries, results)


def calculate_many_marginals(
    potentials: CliqueVector,
    marginal_queries: Sequence[Clique],
    total: float = 1.0,
    belief_propagation_oracle: MarginalOracle = message_passing_stable,
    *,
    constraints: Sequence[Constraint] = (),
) -> CliqueVector:
  """Calculate marginals for all projections using belief propagation.

  Implements Algorithm from section 10.3 in Koller and Friedman.
  This method may be faster than calling variable_elimination many times.
  Note: this implementation is experimental, and further work may be needed
  to optimize it. Contributions are welcome.

  Args:
      potentials: Potentials of a graphical model.
      marginal_queries: a list of cliques whose marginals are desired.
      constraints: Structural constraints folded into potentials as
          ``-inf``/``0`` factors before inference.

  Returns:
      A CliqueVector, where each defined over the list of input marginal_queries.
  """
  potentials = fold_constraints(potentials, constraints)

  domain = potentials.domain
  jtree = junction_tree.make_junction_tree(
      potentials.domain, potentials.cliques
  )[0]
  max_cliques = junction_tree.maximal_cliques(jtree)
  neighbors = {i: tuple(jtree.neighbors(i)) for i in max_cliques}

  # TODO: let's see if we can get rid of this similar to message_passing_fast
  potentials = potentials.expand(max_cliques)

  # TODO: allow these to take in an optional junction tree
  marginals = belief_propagation_oracle(potentials, total)

  # first calculate P(Cj | Ci) for all neighbors Ci, Cj
  conditional = {}
  for Ci in max_cliques:
    for Cj in neighbors[Ci]:
      Cj: Clique  # networkx lacks a precise type annotation.
      Sij = tuple(set(Cj) & set(Ci))
      Z = marginals.project(Cj)
      Z_sep = Z.project(Sij)
      denom = Z_sep.expand(Z.domain)
      safe_div = jnp.where(denom.values != 0, Z.values / denom.values, 0.0)
      conditional[(Cj, Ci)] = Factor(Z.domain, safe_div)

  # now iterate through pairs of cliques in order of distance
  # not sure why this API changed and why we need to do this hack.
  nx.set_edge_attributes(jtree, values=1.0, name="weight")  # type: ignore
  pred, dist = nx.floyd_warshall_predecessor_and_distance(
      jtree
  )  # , weight=None)

  def order_fn(x):
    return dist[x[0]][x[1]]

  results = {}
  for Ci, Cj in sorted(itertools.combinations(max_cliques, 2), key=order_fn):
    if dist[Ci][Cj] == math.inf:
      continue
    Cl = pred[Ci][Cj]
    Y = conditional[(Cj, Cl)]
    if Cl == Ci:
      X = marginals[Ci]
      results[(Ci, Cj)] = results[(Cj, Ci)] = X * Y
    else:
      X = results[(Ci, Cl)]
      S = set(Cl) - set(Ci) - set(Cj)
      results[(Ci, Cj)] = results[(Cj, Ci)] = (X * Y).sum(tuple(S))

  results = {
      domain.canonical(key[0] + key[1]): val for key, val in results.items()
  }

  answers = {}
  for cl in marginal_queries:
    for attr in results:
      if set(cl) <= set(attr):
        answers[cl] = results[attr].project(cl)
        break
    if cl not in answers:
      # just use variable elimination
      answers[cl] = variable_elimination(potentials, cl, total)

  return CliqueVector(domain, marginal_queries, answers)


def kron_query(
    potentials: CliqueVector,
    query_factors: dict[str, jax.Array],
    total: float = 1,
    suffix: str = "_answer",
    *,
    constraints: Sequence[Constraint] = (),
) -> Factor:
  """Compute a Kronecker-product query.

  Args:
      potentials: Potentials of a graphical model.
      query_factors: Mapping from attribute names to query matrices.
      total: Normalization constant.
      suffix: Suffix for the answer attributes.
      constraints: Structural constraints. Raises ValueError if non-empty.
  """
  if constraints:
    raise ValueError(
        "kron_query does not support constraints. Fold them into"
        " potentials before calling kron_query."
    )
  new_factors: dict[Clique, Factor] = {}
  extra_domain: dict[Attribute, int] = {}
  extra_cliques: list[Clique] = []
  target_clique: list[Attribute] = []

  for key in query_factors:
    key2 = key + suffix
    values = query_factors[key]
    dom = Domain([key2, key], values.shape)
    new_factors[(key2, key)] = Factor(dom, values).log()
    extra_domain[key2] = values.shape[0]
    extra_cliques.append((key2, key))
    target_clique.append(key2)

  domain = potentials.domain.merge(Domain.fromdict(extra_domain))
  cliques = tuple(potentials.cliques) + tuple(extra_cliques)
  inputs = CliqueVector(domain, cliques, new_factors)
  return variable_elimination(inputs, tuple(target_clique), total)
