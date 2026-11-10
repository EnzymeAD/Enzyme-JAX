"""End-to-end numerics of the distributed compiler on small JAX workloads.

Each workload is exported to Shardy-annotated StableHLO, searched, finalized
and exported by distributed-to-stablehlo, then run on 16 XLA CPU devices from
global inputs and compared with the unsharded reference. Beyond numerical
agreement, a case checks only what its workload exists to exercise: that a
frozen boundary costs communication, or that a sharded constant is sliced.

Sharding constraints alone do not force communication: the search binds
logical axes and the entry/result layouts freely. Most workloads therefore
build in a structural reason for one (a contraction over a sharded
dimension, a value used both as itself and transposed, ...), with enough
compute that sharding pays. Others instead freeze a layout that forces a
particular lowering path, such as a sharded constant. Most cases don't assert
which collectives a winner uses, since the search may legitimately choose
another decomposition, and only log the kinds they exported; a case whose
coverage depends on the decomposition pins the counts of the kinds that show
it.

Two cost settings on the same 16-device physical mesh reach different
winners: the default roofline favours gathers, slices and replication, while
cheap collectives favour permutes, reduce-scatters and all-reduces. Every
workload runs under both.
"""

import os
import re
from typing import Callable, NamedTuple, Optional

import numpy as np
from absl.testing import absltest, parameterized

import jax
import jax.numpy as jnp
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

from distributed_test_utils import (
    NUM_DEVICES,
    PHYSICAL_MESH_16,
    PHYSICAL_MESH_16_CHEAP_COLLECTIVES,
    assert_all_close,
    build_export_pipeline_argv,
    build_reference_pipeline_argv,
    export_shardy_module,
    exported_collective_kinds,
    run_exported,
    run_reference,
    run_through_cli_pipeline,
)

jax.config.update("jax_use_shardy_partitioner", True)
# Must precede any use of a jax backend.
jax.config.update("jax_num_cpu_devices", NUM_DEVICES)

MESH = AbstractMesh((4, 4), ("a", "b"), axis_types=(AxisType.Auto,) * 2)
SEARCH_BEAM_SIZE = 10
TOLERANCE = 1e-4
N = 1024


def constrain(x, *spec):
    return jax.lax.with_sharding_constraint(
        x, NamedSharding(MESH, PartitionSpec(*spec))
    )


def tp_mlp(x, w1, w2):
    """One token through large weights: sharding the hidden dimension beats
    replicating the weights, and the second matmul then contracts over it
    (an all-reduce)."""
    h = jnp.tanh(x @ constrain(w1, None, "a") / np.sqrt(N))
    return (h @ constrain(w2, "a", None) / np.sqrt(4 * N),)


def softmax_both(x):
    """Softmax along each dimension in turn: each wants the other dimension
    local (a gather and a slice, or partial reductions)."""
    y = jax.nn.softmax(constrain(x, "a", None), axis=1)
    return (jax.nn.softmax(constrain(y, None, "a"), axis=0),)


def outer_product(x):
    """`y @ y.T` reads `y` both as rows and as columns of the result (a local
    slice of a replicated copy, or a permute)."""
    y = constrain(jnp.tanh(constrain(x, ("a", "b"), None)), ("a", "b"), None)
    return (y @ y.T / np.sqrt(y.shape[1]),)


def transpose_add(x, w):
    """A 2-D tiled matmul result added to its own transpose: tile (i, j)
    needs tile (j, i) (a permute)."""
    y = jnp.tanh(x @ w / np.sqrt(N))
    return (y + y.T,)


def take_after_matmul(x, w, idx):
    """A gather reads the whole matmul result, so the contraction's partial
    sums must meet (a reduce-scatter and the collectives around it)."""
    y = constrain(jnp.tanh(x @ w / np.sqrt(w.shape[0])), ("a", "b"))
    return (jnp.take(y, idx),)


def strided(x):
    """No power-of-two mesh axis can bind the major digit 3 of `x`'s `3 * M`
    dimension, so only its minor digit can be sharded: a strided entry
    boundary, which the export relays out in its global entry."""
    y = jnp.reshape(constrain(x, "a"), (3, -1))
    y = y + jax.lax.broadcasted_iota(jnp.float32, y.shape, 0)
    return (jnp.tanh(y),)


CONSTANT_ROWS = 2
CONSTANT_COLUMNS = NUM_DEVICES
# Distinct values, so a device reading another device's tile of a constant
# computes a visibly wrong result.
CONSTANT = np.arange(CONSTANT_ROWS * CONSTANT_COLUMNS, dtype=np.float32)


def constant_sharded(x):
    """A non-splat constant multiplied into a sharded vector: each device
    slices its own tile out of the global literal."""
    return (x * CONSTANT,)


def constant_reordered(x):
    """A constant applied after a reshape merges an unsharded major dimension
    with a sharded minor one: the merged dimension's device-local factor sits
    major to its sharded factor, so the constant's literal must be permuted
    into the canonical factor order before each device slices its tile."""
    y = jnp.reshape(x, (-1,)) * CONSTANT
    return (jnp.reshape(y, x.shape),)


def local_digits_split(x):
    """A vector sharded on one mesh axis, reshaped to (4, 4, 16) with the last
    dimension sharded on both: the vector's dimension carries two device-local
    digits (the reshape's 4 and 16 factors) beside its mesh digit, and the
    collectives around the kernel place them into the local tile. Strides in
    the wrong order transpose that tile."""
    return (jnp.reshape(jnp.tanh(x), (4, 4, 16)),)


class Workload(NamedTuple):
    fn: Callable
    # One (shape, dtype) per argument; an integer argument is an index into
    # an array of length `index_bound`.
    arguments: list
    index_bound: int = 0
    # Layouts main declares for its arguments and results (PartitionSpecs over
    # MESH). The pipeline freezes them, so the export keeps them at the
    # boundary; None leaves the boundary to the search.
    argument_specs: tuple = None
    result_specs: tuple = None
    # Whether a frozen boundary is declared unlike what the search would pick,
    # so that keeping it must cost communication.
    expects_communication: bool = True
    # Whether the winner must slice a sharded constant (dynamic_slice).
    expects_constant_slice: bool = False
    # Collective kinds whose exported counts must match exactly, for a case
    # that covers a layout only one decomposition produces; other kinds are
    # free.
    expected_kinds: Optional[dict] = None


WORKLOADS = {
    "tp_mlp": Workload(
        tp_mlp,
        [((1, N), jnp.float32), ((N, 4 * N), jnp.float32), ((4 * N, N), jnp.float32)],
    ),
    "softmax_both": Workload(softmax_both, [((N, N), jnp.float32)]),
    "outer_product": Workload(outer_product, [((N, 256), jnp.float32)]),
    "transpose_add": Workload(
        transpose_add, [((N, N), jnp.float32), ((N, N), jnp.float32)]
    ),
    "take_after_matmul": Workload(
        take_after_matmul,
        [((16 * N, 256), jnp.float32), ((256,), jnp.float32), ((64,), jnp.int32)],
        index_bound=16 * N,
    ),
    "strided": Workload(strided, [((48 * N,), jnp.float32)]),
    # Frozen boundaries, declared unlike the layouts the search picks for the
    # same workloads unfrozen, so keeping them costs boundary communication.
    "tp_mlp_frozen": Workload(
        tp_mlp,
        [((1, N), jnp.float32), ((N, 4 * N), jnp.float32), ((4 * N, N), jnp.float32)],
        argument_specs=(
            PartitionSpec(),
            PartitionSpec("a", None),
            PartitionSpec(None, "b"),
        ),
        result_specs=(PartitionSpec(None, ("a", "b")),),
    ),
    "transpose_add_frozen": Workload(
        transpose_add,
        [((N, N), jnp.float32), ((N, N), jnp.float32)],
        argument_specs=(PartitionSpec(None, "a"), PartitionSpec("b", None)),
        result_specs=(PartitionSpec("b", "a"),),
    ),
    "softmax_both_frozen": Workload(
        softmax_both,
        [((N, N), jnp.float32)],
        argument_specs=(PartitionSpec(None, "b"),),
        result_specs=(PartitionSpec(("a", "b"), None),),
    ),
    # Frozen so that the constant is sharded rather than replicated; the
    # boundaries match the computation, so they need no communication.
    "constant_sharded": Workload(
        constant_sharded,
        [((CONSTANT_ROWS * CONSTANT_COLUMNS,), jnp.float32)],
        argument_specs=(PartitionSpec(("a", "b")),),
        result_specs=(PartitionSpec(("a", "b")),),
        expects_communication=False,
        expects_constant_slice=True,
    ),
    "constant_reordered": Workload(
        constant_reordered,
        [((CONSTANT_ROWS, CONSTANT_COLUMNS), jnp.float32)],
        argument_specs=(PartitionSpec(None, ("a", "b")),),
        result_specs=(PartitionSpec(None, ("a", "b")),),
        expects_communication=False,
        expects_constant_slice=True,
    ),
    # Frozen so that the vector's dimension carries two device-local digits
    # (its 4 and 16 factors) next to its one mesh digit. Both cost settings
    # keep the digits on one dimension through a collective (the relabeling
    # at the entry, a local slice, or the all-to-all into the reshaped
    # layout); a winner resharding the reshaped tensor instead would move
    # them on separate dimensions, so the all-to-all count is pinned.
    "local_digits_split": Workload(
        local_digits_split,
        [((4 * 4 * 16,), jnp.float32)],
        argument_specs=(PartitionSpec("b"),),
        result_specs=(PartitionSpec(None, None, ("a", "b")),),
        expected_kinds={"all_to_all": 1},
    ),
}

MESHES = {
    "default_costs": PHYSICAL_MESH_16,
    "cheap_collectives": PHYSICAL_MESH_16_CHEAP_COLLECTIVES,
}


def named_shardings(specs):
    return tuple(NamedSharding(MESH, spec) for spec in specs)


def main_signature(text):
    return next(line for line in text.splitlines() if "func.func public @main" in line)


def slices_a_constant(text):
    """Whether some dynamic_slice reads a non-splat f32 constant, directly or
    through a reshape of it: a list literal, or a large one printed as hex.
    Collectives also lower to dynamic_slices, and Shardy slices its own integer
    offset tables, so neither a bare dynamic_slice nor an integer literal is
    evidence."""
    names = re.findall(
        r"(%[\w.]+) = stablehlo\.constant dense<[\[\"][^>]*> : tensor<[\dx]*f32>",
        text,
    )
    for name in list(names):
        names += re.findall(
            r"(%[\w.]+) = stablehlo\.reshape " + re.escape(name) + r" :", text
        )
    return any(f"stablehlo.dynamic_slice {name}," in text for name in names)


def concrete_inputs(workload, seed=0):
    rng = np.random.default_rng(seed)
    inputs = []
    for shape, dtype in workload.arguments:
        if jnp.issubdtype(dtype, jnp.integer):
            inputs.append(rng.integers(0, workload.index_bound, shape).astype(dtype))
        else:
            inputs.append(rng.standard_normal(shape).astype(dtype))
    return inputs


class DistributedNumericsTest(parameterized.TestCase):
    @parameterized.named_parameters(
        (f"{workload}_{mesh}", workload, mesh)
        for workload in WORKLOADS
        for mesh in MESHES
    )
    def test_matches_unsharded_reference(self, workload_name, mesh_name):
        workload = WORKLOADS[workload_name]
        avals = [
            jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in workload.arguments
        ]
        frozen = workload.argument_specs is not None
        if frozen:
            text = export_shardy_module(
                workload.fn,
                *avals,
                in_shardings=named_shardings(workload.argument_specs),
                out_shardings=named_shardings(workload.result_specs),
            )
            # Every declared layout reaches main, where the pipeline freezes it.
            self.assertEqual(
                main_signature(text).count("sdy.sharding = "),
                len(workload.argument_specs) + len(workload.result_specs),
            )
        else:
            text = export_shardy_module(workload.fn, *avals)
        dump_dir = os.environ.get("DISTRIBUTED_NUMERICS_DUMP_DIR")

        export = run_through_cli_pipeline(
            text,
            lambda path: build_export_pipeline_argv(path, SEARCH_BEAM_SIZE),
            MESHES[mesh_name],
            dump_dir=dump_dir,
            dump_name=f"{workload_name}_{mesh_name}.export.mlir",
        )
        kinds = exported_collective_kinds(export)
        print(f"{workload_name} ({mesh_name}): exported {kinds or 'no communication'}")
        if frozen and workload.expects_communication:
            self.assertTrue(kinds, "a frozen boundary exported no communication")
        if workload.expects_constant_slice:
            self.assertTrue(
                slices_a_constant(export),
                "the constant was not sliced (the search may have kept it replicated)",
            )

        inputs = concrete_inputs(workload)
        expected = run_reference(
            run_through_cli_pipeline(
                text, build_reference_pipeline_argv, MESHES[mesh_name]
            ),
            inputs,
        )
        actual = run_exported(export, inputs)
        assert_all_close(
            actual, expected, TOLERANCE, TOLERANCE, context=f"Exported {kinds}."
        )
        if workload.expected_kinds is not None:
            self.assertEqual(
                {kind: kinds.get(kind, 0) for kind in workload.expected_kinds},
                workload.expected_kinds,
                "the winner's decomposition does not cover this case's layout",
            )


if __name__ == "__main__":
    from test_utils import fix_paths

    fix_paths()
    absltest.main()
