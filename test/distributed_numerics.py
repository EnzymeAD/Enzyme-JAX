"""End-to-end numerics of the distributed compiler on small JAX workloads.

Each workload is exported to Shardy-annotated StableHLO, searched, finalized
and exported by distributed-to-stablehlo, then run on 16 XLA CPU devices from
global inputs and compared with the unsharded reference. Beyond numerical
agreement, a case checks only that a frozen boundary costs communication.

Sharding constraints alone do not force communication: the search binds
logical axes and the entry/result layouts freely. Most workloads therefore
build in a structural reason for one (a contraction over a sharded
dimension, a value used both as itself and transposed, ...), with enough
compute that sharding pays. Others instead freeze a layout that forces a
particular lowering path, such as a sharded constant. No case asserts which
collectives a winner uses, since the search may legitimately choose another
decomposition; the exported kinds are only logged.

Two cost settings on the same 16-device physical mesh reach different
winners: the default roofline favours gathers, slices and replication, while
cheap collectives favour permutes, reduce-scatters and all-reduces. Every
workload runs under both.

A planned unit skips the search: a bound distributed module holding a
derivation unit is lowered from a given segment plan (the lowering pipeline's
`segment-plan`), exported and compared with numpy. It tests one lowering of a
unit without pinning what a search would choose. A chunked program, whose
items carry hand-written `distributed.chunk` attributes, is lowered the same
way with them and without them, and the two results are compared with each
other and with numpy.
"""

import os
import re
from typing import Callable, NamedTuple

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
    device_rank_argument_index,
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


def fft_1d(x):
    """A 1-D FFT, whose transformed dimension is local in its base case:
    sharding it takes a derivation (Cooley-Tukey: local DFTs, a twiddle and
    a relayout between them)."""
    return (jnp.fft.fft(x),)


def fft_2d(x):
    """A 2-D FFT over both dimensions: each is local in its base case, so
    sharding either takes a derivation."""
    return (jnp.fft.fft2(x),)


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
    ),
    "constant_reordered": Workload(
        constant_reordered,
        [((CONSTANT_ROWS, CONSTANT_COLUMNS), jnp.float32)],
        argument_specs=(PartitionSpec(None, ("a", "b")),),
        result_specs=(PartitionSpec(None, ("a", "b")),),
        expects_communication=False,
    ),
    # Frozen so that the vector's dimension carries two device-local digits
    # (its 4 and 16 factors) next to its one mesh digit.
    "local_digits_split": Workload(
        local_digits_split,
        [((4 * 4 * 16,), jnp.float32)],
        argument_specs=(PartitionSpec("b"),),
        result_specs=(PartitionSpec(None, None, ("a", "b")),),
    ),
    # Small, because deriving an fft's frontier grows quickly with its size.
    # This covers both the 1-D and 2-D workloads.
    "fft_1d": Workload(fft_1d, [((4096,), jnp.complex64)]),
    "fft_2d": Workload(fft_2d, [((32, 32), jnp.complex64)]),
    # Frozen sharded across the whole mesh at both ends, so keeping the
    # boundary costs communication; the search may still gather around the
    # unit.
    "fft_1d_frozen": Workload(
        fft_1d,
        [((4096,), jnp.complex64)],
        argument_specs=(PartitionSpec(("a", "b")),),
        result_specs=(PartitionSpec(("a", "b")),),
    ),
    "fft_2d_frozen": Workload(
        fft_2d,
        [((32, 32), jnp.complex64)],
        argument_specs=(PartitionSpec("a", "b"),),
        result_specs=(PartitionSpec("a", "b"),),
    ),
}

MESHES = {
    "default_costs": PHYSICAL_MESH_16,
    "cheap_collectives": PHYSICAL_MESH_16_CHEAP_COLLECTIVES,
}

# Workloads also run with each device's rank read from an argument
# (--distributed-rank-argument), one per emitter of stablehlo.partition_id in
# their exports: Shardy's offset table for a sharded constant, and a base
# case's decoding of the device's mesh coordinates.
RANK_ARGUMENT_WORKLOADS = ("constant_sharded", "fft_1d_frozen")


def named_shardings(specs):
    return tuple(NamedSharding(MESH, spec) for spec in specs)


def main_signature(text):
    return next(line for line in text.splitlines() if "func.func public @main" in line)


def export_workload(workload):
    """`workload` as Shardy-annotated StableHLO, its main declaring the
    workload's layouts when it has them."""
    avals = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in workload.arguments]
    if workload.argument_specs is None:
        return export_shardy_module(workload.fn, *avals)
    return export_shardy_module(
        workload.fn,
        *avals,
        in_shardings=named_shardings(workload.argument_specs),
        out_shardings=named_shardings(workload.result_specs),
    )


def concrete_inputs(arguments, index_bound=0, seed=0):
    """Random inputs for `arguments`, (shape, dtype) pairs; an integer argument
    is drawn from [0, `index_bound`)."""
    rng = np.random.default_rng(seed)
    inputs = []
    for shape, dtype in arguments:
        if jnp.issubdtype(dtype, jnp.integer):
            inputs.append(rng.integers(0, index_bound, shape).astype(dtype))
        elif jnp.issubdtype(dtype, jnp.complexfloating):
            real, imaginary = rng.standard_normal((2,) + shape)
            inputs.append((real + 1j * imaginary).astype(dtype))
        else:
            inputs.append(rng.standard_normal(shape).astype(dtype))
    return inputs


# A sort of 8 as bound distributed IR: one derivation unit in @main, on a mesh
# of one axis of 2, which holds the top digit of the input and of the result.
SORT_UNIT = """
!p0 = !distributed.physical_comm_axis<2, 1>
!l4 = !distributed.device_local_axis<4>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%f0 = axis.factor %p0 : !p0 <2, 1>
%held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
%l1 = distributed.DeviceLocalAxis 4 : <4>
%f1 = axis.factor %l1 : !l4 <4, 1>
%local = axis.product (%f1 : !axis.axis_factor<!l4, 4, 1>)
%whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!l4, 4, 1>)
"distributed.DistributedFunction"(%whole, %whole) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%g: tensor<8xf32>):
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    %t = distributed.Term "sort"(%arg0) roles <([i])->([i]) {i=8}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<8xf32>) -> tensor<8xf32>
    distributed.DistributedYield (%t : tensor<8xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
  distributed.DistributedYield (%y : tensor<8xf32>)
}) : (!axis.factor_group<8>, !axis.factor_group<8>) -> ()
}
"""


# A stencil of radius 1, two steps, on 32x8 data with a 3x3 kernel, as bound
# distributed IR: one term kernel in @main, the kernel the manifest makes of a
# stencil unit holding dimension 0's middle digits, on a mesh of two axes of
# 2, axis 0 major. The rows are digits [local 2, p0, p1, local 4], so each
# device holds two blocks of 4 rows, b and b + 4. The kernel is written as the
# manifest would leave it, so the case tests the held stencil's term kernel
# alone, lowered without a plan.
STENCIL_UNIT = """
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
!l4 = !distributed.device_local_axis<4>
!l8 = !distributed.device_local_axis<8>
!l3 = !distributed.device_local_axis<3>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0, !p1]
%mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !p0, !p1
%f0 = axis.factor %mesh#0 : !p0 <2, 1>
%f1 = axis.factor %mesh#1 : !p1 <2, 1>
%l1 = distributed.DeviceLocalAxis 2 : <2>
%f6 = axis.factor %l1 : !l2 <2, 1>
%l2 = distributed.DeviceLocalAxis 4 : <4>
%f2 = axis.factor %l2 : !l4 <4, 1>
%l3 = distributed.DeviceLocalAxis 8 : <8>
%f3 = axis.factor %l3 : !l8 <8, 1>
%l4 = distributed.DeviceLocalAxis 3 : <3>
%f4 = axis.factor %l4 : !l3 <3, 1>
%l5 = distributed.DeviceLocalAxis 3 : <3>
%f5 = axis.factor %l5 : !l3 <3, 1>
%rows = axis.product (%f6 : !axis.axis_factor<!l2, 2, 1>, %f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!p1, 2, 1>, %f2 : !axis.axis_factor<!l4, 4, 1>)
%columns = axis.product (%f3 : !axis.axis_factor<!l8, 8, 1>)
%taps0 = axis.product (%f4 : !axis.axis_factor<!l3, 3, 1>)
%taps1 = axis.product (%f5 : !axis.axis_factor<!l3, 3, 1>)
"distributed.DistributedFunction"(%rows, %columns, %taps0, %taps1) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, function_type = (tensor<32x8xf32>, tensor<3x3xf32>) -> tensor<32x8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%u: tensor<32x8xf32>, %k: tensor<3x3xf32>):
  %x = distributed.CastGlobalToLocal %u axes (%rows : !axis.factor_group<32>, %columns : !axis.factor_group<8>) : tensor<32x8xf32> -> tensor<1x1xf32>
  %w = distributed.CastGlobalToLocal %k axes (%taps0 : !axis.factor_group<3>, %taps1 : !axis.factor_group<3>) : tensor<3x3xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>, %w : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<32>, %columns : !axis.factor_group<8>, %taps0 : !axis.factor_group<3>, %taps1 : !axis.factor_group<3>) {
  ^bb0(%data: tensor<32x8xf32>, %kernel: tensor<3x3xf32>):
    %t = distributed.Term "stencil"(%data, %kernel) roles <([i, j], [k, l])->([i, j]) {i=32, j=8, k=3, l=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<32x8xf32>, tensor<3x3xf32>) -> tensor<32x8xf32>
    distributed.DistributedYield (%t : tensor<32x8xf32>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%rows : !axis.factor_group<32>, %columns : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<32x8xf32>
  distributed.DistributedYield (%y : tensor<32x8xf32>)
}) : (!axis.factor_group<32>, !axis.factor_group<8>, !axis.factor_group<3>, !axis.factor_group<3>) -> ()
}
"""


def stencil_reference(data, kernel):
    """`data` cross-correlated twice with the 3x3 `kernel`, taking the data as
    zero outside the tensor at each step."""
    for _ in range(2):
        padded = np.pad(data, 1)
        data = sum(
            kernel[row, column]
            * padded[row : row + data.shape[0], column : column + data.shape[1]]
            for row in range(3)
            for column in range(3)
        )
    return data


# A rotate along dimension 1 of 8x32 data, after a batch dimension, as bound
# distributed IR: one term kernel in @main. The rotated dimension's 32 are
# held as STENCIL_UNIT's rows are: digits [local 2, p0, p1, local 4] on a
# mesh of two axes of 2, axis 0 major, so each device holds two blocks of 4,
# b and b + 4, and the group's end devices move the received strips one local
# block along, wrapping around. AMOUNT is replaced by the rotation's amount.
ROTATE_UNIT = """
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
!l4 = !distributed.device_local_axis<4>
!l8 = !distributed.device_local_axis<8>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0, !p1]
%mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !p0, !p1
%f0 = axis.factor %mesh#0 : !p0 <2, 1>
%f1 = axis.factor %mesh#1 : !p1 <2, 1>
%l1 = distributed.DeviceLocalAxis 2 : <2>
%f6 = axis.factor %l1 : !l2 <2, 1>
%l2 = distributed.DeviceLocalAxis 4 : <4>
%f2 = axis.factor %l2 : !l4 <4, 1>
%l3 = distributed.DeviceLocalAxis 8 : <8>
%f3 = axis.factor %l3 : !l8 <8, 1>
%rotated = axis.product (%f6 : !axis.axis_factor<!l2, 2, 1>, %f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!p1, 2, 1>, %f2 : !axis.axis_factor<!l4, 4, 1>)
%batch = axis.product (%f3 : !axis.axis_factor<!l8, 8, 1>)
"distributed.DistributedFunction"(%batch, %rotated) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<8x32xf32>) -> tensor<8x32xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%u: tensor<8x32xf32>):
  %x = distributed.CastGlobalToLocal %u axes (%batch : !axis.factor_group<8>, %rotated : !axis.factor_group<32>) : tensor<8x32xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<8>, %rotated : !axis.factor_group<32>) {
  ^bb0(%data: tensor<8x32xf32>):
    %t = distributed.Term "rotate"(%data) roles <([i, j])->([i, j]) {i=8, j=32}> params {amount = AMOUNT, dimension = 1} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x32xf32>) -> tensor<8x32xf32>
    distributed.DistributedYield (%t : tensor<8x32xf32>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<8>, %rotated : !axis.factor_group<32>) : tensor<1x1xf32> -> tensor<8x32xf32>
  distributed.DistributedYield (%y : tensor<8x32xf32>)
}) : (!axis.factor_group<8>, !axis.factor_group<32>) -> ()
}
"""


# A scan of 32 rows by 2 as bound distributed IR: one derivation unit in @main,
# on a mesh of two axes of 2, axis 0 major, which hold the rows' top two
# digits, so each device holds one block of 8 rows. Under
# SCAN_BLOCK_HELD_PLAN the unit lowers through the scan's block rule as a
# graph: each device scans its block, the blocks' totals are gathered and
# scanned exclusively, sliced back, and combined with the blocks, a kernel of
# two operands. `monoid` is add, with the 2 a batch, or affine, with the 2
# the pair (a, b).
SCAN_UNIT = """
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
!l8 = !distributed.device_local_axis<8>
!l2 = !distributed.device_local_axis<2>
module {{
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0, !p1]
%mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !p0, !p1
%f0 = axis.factor %mesh#0 : !p0 <2, 1>
%f1 = axis.factor %mesh#1 : !p1 <2, 1>
%l1 = distributed.DeviceLocalAxis 8 : <8>
%f2 = axis.factor %l1 : !l8 <8, 1>
%l2 = distributed.DeviceLocalAxis 2 : <2>
%f3 = axis.factor %l2 : !l2 <2, 1>
%held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!p1, 2, 1>)
%block = axis.product (%f2 : !axis.axis_factor<!l8, 8, 1>)
%pair = axis.product (%f3 : !axis.axis_factor<!l2, 2, 1>)
%rows = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!p1, 2, 1>, %f2 : !axis.axis_factor<!l8, 8, 1>)
"distributed.DistributedFunction"(%rows, %pair) <{{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<32x2xf32>) -> tensor<32x2xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}}> ({{
^bb0(%g: tensor<32x2xf32>):
  %x = distributed.CastGlobalToLocal %g axes (%rows : !axis.factor_group<32>, %pair : !axis.factor_group<2>) : tensor<32x2xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<4>, %block : !axis.factor_group<8>, %pair : !axis.factor_group<2>) {{
  ^bb0(%arg0: tensor<32x2xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j])->([i, j]) {{i=32, j=2}}> params {{monoid = "{monoid}"}} {{distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>}} : (tensor<32x2xf32>) -> tensor<32x2xf32>
    distributed.DistributedYield (%t : tensor<32x2xf32>)
  }} {{distributed.derivation_unit}}
  %y = distributed.CastLocalToGlobal %r axes (%rows : !axis.factor_group<32>, %pair : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<32x2xf32>
  distributed.DistributedYield (%y : tensor<32x2xf32>)
}}) : (!axis.factor_group<32>, !axis.factor_group<2>) -> ()
}}
"""


def affine_scan_reference(x):
    """The inclusive scan of the affine maps x -> a x + b along dimension 0,
    each row a pair (a, b), where (a1, b1) then (a2, b2) is (a1 a2, a2 b1 +
    b2)."""
    result = np.empty(x.shape, dtype=np.float64)
    a, b = 1.0, 0.0
    for row, (next_a, next_b) in enumerate(x.astype(np.float64)):
        a, b = a * next_a, next_a * b + next_b
        result[row] = (a, b)
    return result


# A gather of 32 rows from a 64x8 table, as bound distributed IR on a mesh of
# two axes of 4: one kernel whose table holds its rows on both mesh axes, with
# the 32 i32 indices and the result replicated over them, and the edge that
# sums the kernel's partial result over the rows' mesh digits. `rows` lists
# the rows' factors major first: both mesh factors and two device-local ones,
# which `table_rows` names as the kernel's slots (x 0, a 1, y 2, b 3).
GATHER_UNIT = """
!px = !distributed.physical_comm_axis<4, 4>
!py = !distributed.physical_comm_axis<4, 1>
!l2 = !distributed.device_local_axis<2>
!l8 = !distributed.device_local_axis<8>
!l32 = !distributed.device_local_axis<32>
module {{
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!px, !py]
%mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !px, !py
%fx = axis.factor %mesh#0 : !px <4, 1>
%fy = axis.factor %mesh#1 : !py <4, 1>
%la = distributed.DeviceLocalAxis 2 : <2>
%fa = axis.factor %la : !l2 <2, 1>
%lb = distributed.DeviceLocalAxis 2 : <2>
%fb = axis.factor %lb : !l2 <2, 1>
%ll = distributed.DeviceLocalAxis 8 : <8>
%fl = axis.factor %ll : !l8 <8, 1>
%le = distributed.DeviceLocalAxis 32 : <32>
%fe = axis.factor %le : !l32 <32, 1>
%sx = axis.product (%fx : !axis.axis_factor<!px, 4, 1>)
%sa = axis.product (%fa : !axis.axis_factor<!l2, 2, 1>)
%sy = axis.product (%fy : !axis.axis_factor<!py, 4, 1>)
%sb = axis.product (%fb : !axis.axis_factor<!l2, 2, 1>)
%latent = axis.product (%fl : !axis.axis_factor<!l8, 8, 1>)
%edges = axis.product (%fe : !axis.axis_factor<!l32, 32, 1>)
%none = axis.product ()
%held = axis.product (%fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>)
%rows = axis.product ({rows})
%partial = axis.product (%fe : !axis.axis_factor<!l32, 32, 1>, %fl : !axis.axis_factor<!l8, 8, 1>, %fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>)
%summed = axis.product (%fe : !axis.axis_factor<!l32, 32, 1>, %fl : !axis.axis_factor<!l8, 8, 1>)
%map = axis.map %summed to %summed : [!axis.factor_group<256>] [!axis.factor_group<256>]
"distributed.DistributedFunction"(%rows, %latent, %edges) <{{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], []] : unreduced_axes = []>]>, function_type = (tensor<64x8xf32>, tensor<32x1xi32>) -> tensor<32x8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1]] : unreduced_axes = []>]>, sym_name = "main"}}> ({{
^bb0(%t: tensor<64x8xf32>, %i: tensor<32x1xi32>):
  %table = distributed.CastGlobalToLocal %t axes (%rows : !axis.factor_group<64>, %latent : !axis.factor_group<8>) : tensor<64x8xf32> -> tensor<1x1xf32>
  %ids = distributed.CastGlobalToLocal %i axes (%edges : !axis.factor_group<32>, %none : !axis.factor_group<1>) : tensor<32x1xi32> -> tensor<1x1xi32>
  %k = distributed.DistributedKernel (%table : tensor<1x1xf32>, %ids : tensor<1x1xi32>) <[<dim_partitioning_axes = [[{table_rows}], [4]] : unreduced_axes = []>, <dim_partitioning_axes = [[5], []] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[5], [4]] : unreduced_axes = []>]>
    axes (%sx : !axis.factor_group<4>, %sa : !axis.factor_group<2>, %sy : !axis.factor_group<4>, %sb : !axis.factor_group<2>, %latent : !axis.factor_group<8>, %edges : !axis.factor_group<32>) {{
  ^bb0(%arg0: tensor<64x8xf32>, %arg1: tensor<32x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}}> {{distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[{table_rows}], [4]] : unreduced_axes = []>, <dim_partitioning_axes = [[5], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[5], [4]] : unreduced_axes = []>]>}} : (tensor<64x8xf32>, tensor<32x1xi32>) -> tensor<32x8xf32>
    distributed.DistributedYield (%g : tensor<32x8xf32>)
  }}
  %h = distributed.Collective %k : tensor<1x1xf32> on %partial : <4096> to tensor<1x1xf32> on %summed : <256> reduces (%held : !axis.factor_group<16>) maps %map : !axis.map {{
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }}
  %r = distributed.Await %h : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %y = distributed.CastLocalToGlobal %r axes (%edges : !axis.factor_group<32>, %latent : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<32x8xf32>
  distributed.DistributedYield (%y : tensor<32x8xf32>)
}}) : (!axis.factor_group<64>, !axis.factor_group<8>, !axis.factor_group<32>) -> ()
}}
"""

GATHER_ROW_FACTORS = {
    "x": "%fx : !axis.axis_factor<!px, 4, 1>",
    "a": "%fa : !axis.axis_factor<!l2, 2, 1>",
    "y": "%fy : !axis.axis_factor<!py, 4, 1>",
    "b": "%fb : !axis.axis_factor<!l2, 2, 1>",
}
GATHER_ROW_SLOTS = {"x": 0, "a": 1, "y": 2, "b": 3}


def gather_unit(rows):
    """GATHER_UNIT with the table's rows laid out as the factor names `rows`,
    major first."""
    return GATHER_UNIT.format(
        rows=", ".join(GATHER_ROW_FACTORS[name] for name in rows),
        table_rows=", ".join(str(GATHER_ROW_SLOTS[name]) for name in rows),
    )


# A scatter-add of 32 rows of updates into a 64x8 table, as bound distributed
# IR on a mesh of two axes of 4: one kernel whose indices and updates hold
# their edges on both mesh axes (and a device-local factor of 2), with the
# table and the result replicated over them, and the edge that sums the
# kernel's partial result over the edges' mesh digits.
SCATTER_UNIT = """
!px = !distributed.physical_comm_axis<4, 4>
!py = !distributed.physical_comm_axis<4, 1>
!l2 = !distributed.device_local_axis<2>
!l8 = !distributed.device_local_axis<8>
!l64 = !distributed.device_local_axis<64>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!px, !py]
%mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !px, !py
%fx = axis.factor %mesh#0 : !px <4, 1>
%fy = axis.factor %mesh#1 : !py <4, 1>
%le = distributed.DeviceLocalAxis 2 : <2>
%fe = axis.factor %le : !l2 <2, 1>
%ll = distributed.DeviceLocalAxis 8 : <8>
%fl = axis.factor %ll : !l8 <8, 1>
%lr = distributed.DeviceLocalAxis 64 : <64>
%fr = axis.factor %lr : !l64 <64, 1>
%sx = axis.product (%fx : !axis.axis_factor<!px, 4, 1>)
%sy = axis.product (%fy : !axis.axis_factor<!py, 4, 1>)
%se = axis.product (%fe : !axis.axis_factor<!l2, 2, 1>)
%rows = axis.product (%fr : !axis.axis_factor<!l64, 64, 1>)
%latent = axis.product (%fl : !axis.axis_factor<!l8, 8, 1>)
%edges = axis.product (%fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>, %fe : !axis.axis_factor<!l2, 2, 1>)
%none = axis.product ()
%held = axis.product (%fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>)
%partial = axis.product (%fr : !axis.axis_factor<!l64, 64, 1>, %fl : !axis.axis_factor<!l8, 8, 1>, %fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>)
%summed = axis.product (%fr : !axis.axis_factor<!l64, 64, 1>, %fl : !axis.axis_factor<!l8, 8, 1>)
%map = axis.map %summed to %summed : [!axis.factor_group<512>] [!axis.factor_group<512>]
"distributed.DistributedFunction"(%rows, %latent, %edges) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [1]] : unreduced_axes = []>]>, function_type = (tensor<64x8xf32>, tensor<32x1xi32>, tensor<32x8xf32>) -> tensor<64x8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%t: tensor<64x8xf32>, %i: tensor<32x1xi32>, %u: tensor<32x8xf32>):
  %table = distributed.CastGlobalToLocal %t axes (%rows : !axis.factor_group<64>, %latent : !axis.factor_group<8>) : tensor<64x8xf32> -> tensor<1x1xf32>
  %ids = distributed.CastGlobalToLocal %i axes (%edges : !axis.factor_group<32>, %none : !axis.factor_group<1>) : tensor<32x1xi32> -> tensor<1x1xi32>
  %upd = distributed.CastGlobalToLocal %u axes (%edges : !axis.factor_group<32>, %latent : !axis.factor_group<8>) : tensor<32x8xf32> -> tensor<1x1xf32>
  %k = distributed.DistributedKernel (%table : tensor<1x1xf32>, %ids : tensor<1x1xi32>, %upd : tensor<1x1xf32>) <[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2], [4]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>]>
    axes (%sx : !axis.factor_group<4>, %sy : !axis.factor_group<4>, %se : !axis.factor_group<2>, %rows : !axis.factor_group<64>, %latent : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<64x8xf32>, %arg1: tensor<32x1xi32>, %arg2: tensor<32x8xf32>):
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1, 2], [4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>]>} : (tensor<64x8xf32>, tensor<32x1xi32>, tensor<32x8xf32>) -> tensor<64x8xf32>
    distributed.DistributedYield (%s : tensor<64x8xf32>)
  }
  %h = distributed.Collective %k : tensor<1x1xf32> on %partial : <8192> to tensor<1x1xf32> on %summed : <512> reduces (%held : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %r = distributed.Await %h : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %y = distributed.CastLocalToGlobal %r axes (%rows : !axis.factor_group<64>, %latent : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<64x8xf32>
  distributed.DistributedYield (%y : tensor<64x8xf32>)
}) : (!axis.factor_group<64>, !axis.factor_group<8>, !axis.factor_group<32>) -> ()
}
"""

# Two slices that hold a narrow sliced dimension, as bound distributed IR on a
# mesh of two axes of 4, each kernel followed by the edge that sums its
# partial result over both mesh axes:
# - layer 13 of a 32x4x8 stack whose layers are held on both mesh axes,
#   major, above a device-local factor of 2: the window lies in block 6, so
#   the device at coordinates (1, 2) slices its local layer 1 (one-block
#   form). Unequal coordinates catch a mask that swaps the axes;
# - columns 2, 5, 8 and 11 (2:14:3) and rows 1:7 of an 8x32 matrix whose
#   columns are held the same way: the columns lie in blocks 1, 2, 4 and 5 at
#   local columns 0, 1, 0 and 1, each owned by another device (general form),
#   and the rows, wider than half, are sliced locally.
SLICE_UNIT = """
!px = !distributed.physical_comm_axis<4, 4>
!py = !distributed.physical_comm_axis<4, 1>
!l2 = !distributed.device_local_axis<2>
!l4 = !distributed.device_local_axis<4>
!l6 = !distributed.device_local_axis<6>
!l8 = !distributed.device_local_axis<8>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!px, !py]
%mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !px, !py
%fx = axis.factor %mesh#0 : !px <4, 1>
%fy = axis.factor %mesh#1 : !py <4, 1>
%la = distributed.DeviceLocalAxis 2 : <2>
%fa = axis.factor %la : !l2 <2, 1>
%lb = distributed.DeviceLocalAxis 2 : <2>
%fb = axis.factor %lb : !l2 <2, 1>
%lh = distributed.DeviceLocalAxis 4 : <4>
%fh = axis.factor %lh : !l4 <4, 1>
%le = distributed.DeviceLocalAxis 8 : <8>
%fe = axis.factor %le : !l8 <8, 1>
%lr = distributed.DeviceLocalAxis 8 : <8>
%fr = axis.factor %lr : !l8 <8, 1>
%lk = distributed.DeviceLocalAxis 6 : <6>
%fk = axis.factor %lk : !l6 <6, 1>
%lw = distributed.DeviceLocalAxis 4 : <4>
%fw = axis.factor %lw : !l4 <4, 1>
%sx = axis.product (%fx : !axis.axis_factor<!px, 4, 1>)
%sy = axis.product (%fy : !axis.axis_factor<!py, 4, 1>)
%sa = axis.product (%fa : !axis.axis_factor<!l2, 2, 1>)
%sb = axis.product (%fb : !axis.axis_factor<!l2, 2, 1>)
%heads = axis.product (%fh : !axis.axis_factor<!l4, 4, 1>)
%embed = axis.product (%fe : !axis.axis_factor<!l8, 8, 1>)
%rows = axis.product (%fr : !axis.axis_factor<!l8, 8, 1>)
%kept_rows = axis.product (%fk : !axis.axis_factor<!l6, 6, 1>)
%window = axis.product (%fw : !axis.axis_factor<!l4, 4, 1>)
%none = axis.product ()
%held = axis.product (%fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>)
%layers = axis.product (%fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>, %fa : !axis.axis_factor<!l2, 2, 1>)
%columns = axis.product (%fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>, %fb : !axis.axis_factor<!l2, 2, 1>)
%layer_partial = axis.product (%fh : !axis.axis_factor<!l4, 4, 1>, %fe : !axis.axis_factor<!l8, 8, 1>, %fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>)
%layer_summed = axis.product (%fh : !axis.axis_factor<!l4, 4, 1>, %fe : !axis.axis_factor<!l8, 8, 1>)
%layer_map = axis.map %layer_summed to %layer_summed : [!axis.factor_group<32>] [!axis.factor_group<32>]
%column_partial = axis.product (%fk : !axis.axis_factor<!l6, 6, 1>, %fw : !axis.axis_factor<!l4, 4, 1>, %fx : !axis.axis_factor<!px, 4, 1>, %fy : !axis.axis_factor<!py, 4, 1>)
%column_summed = axis.product (%fk : !axis.axis_factor<!l6, 6, 1>, %fw : !axis.axis_factor<!l4, 4, 1>)
%column_map = axis.map %column_summed to %column_summed : [!axis.factor_group<24>] [!axis.factor_group<24>]
"distributed.DistributedFunction"(%layers, %heads, %embed, %rows, %columns, %none, %kept_rows, %window) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[3], [4]] : unreduced_axes = []>]>, function_type = (tensor<32x4x8xf32>, tensor<8x32xf32>) -> (tensor<1x4x8xf32>, tensor<6x4xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[5], [1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[6], [7]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%s: tensor<32x4x8xf32>, %m: tensor<8x32xf32>):
  %stack = distributed.CastGlobalToLocal %s axes (%layers : !axis.factor_group<32>, %heads : !axis.factor_group<4>, %embed : !axis.factor_group<8>) : tensor<32x4x8xf32> -> tensor<1x1x1xf32>
  %matrix = distributed.CastGlobalToLocal %m axes (%rows : !axis.factor_group<8>, %columns : !axis.factor_group<32>) : tensor<8x32xf32> -> tensor<1x1xf32>
  %k1 = distributed.DistributedKernel (%stack : tensor<1x1x1xf32>) <[<dim_partitioning_axes = [[0, 1, 2], [3], [4]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) <[<dim_partitioning_axes = [[], [3], [4]] : unreduced_axes = []>]>
    axes (%sx : !axis.factor_group<4>, %sy : !axis.factor_group<4>, %sa : !axis.factor_group<2>, %heads : !axis.factor_group<4>, %embed : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<32x4x8xf32>):
    %layer = stablehlo.slice %arg0 [13:14, 0:4, 0:8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], [3], [4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [3], [4]] : unreduced_axes = []>]>} : (tensor<32x4x8xf32>) -> tensor<1x4x8xf32>
    distributed.DistributedYield (%layer : tensor<1x4x8xf32>)
  }
  %h1 = distributed.Collective %k1 : tensor<1x1x1xf32> on %layer_partial : <512> to tensor<1x1x1xf32> on %layer_summed : <32> reduces (%held : !axis.factor_group<16>) maps %layer_map : !axis.map {
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }
  %r1 = distributed.Await %h1 : <tensor<1x1x1xf32>> -> tensor<1x1x1xf32>
  %y1 = distributed.CastLocalToGlobal %r1 axes (%none : !axis.factor_group<1>, %heads : !axis.factor_group<4>, %embed : !axis.factor_group<8>) : tensor<1x1x1xf32> -> tensor<1x4x8xf32>
  %k2 = distributed.DistributedKernel (%matrix : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[4], [5]] : unreduced_axes = []>]>
    axes (%rows : !axis.factor_group<8>, %sx : !axis.factor_group<4>, %sy : !axis.factor_group<4>, %sb : !axis.factor_group<2>, %kept_rows : !axis.factor_group<6>, %window : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8x32xf32>):
    %column = stablehlo.slice %arg0 [1:7, 2:14:3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4], [5]] : unreduced_axes = []>]>} : (tensor<8x32xf32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%column : tensor<6x4xf32>)
  }
  %h2 = distributed.Collective %k2 : tensor<1x1xf32> on %column_partial : <384> to tensor<1x1xf32> on %column_summed : <24> reduces (%held : !axis.factor_group<16>) maps %column_map : !axis.map {
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }
  %r2 = distributed.Await %h2 : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %y2 = distributed.CastLocalToGlobal %r2 axes (%kept_rows : !axis.factor_group<6>, %window : !axis.factor_group<4>) : tensor<1x1xf32> -> tensor<6x4xf32>
  distributed.DistributedYield (%y1 : tensor<1x4x8xf32>, %y2 : tensor<6x4xf32>)
}) : (!axis.factor_group<32>, !axis.factor_group<4>, !axis.factor_group<8>, !axis.factor_group<8>, !axis.factor_group<32>, !axis.factor_group<1>, !axis.factor_group<6>, !axis.factor_group<4>) -> ()
}
"""


class PlannedUnit(NamedTuple):
    # Bound distributed IR whose @main holds the unit (or, in a chunked program
    # without one, the kernels and edges).
    module: str
    # The unit's segment plan, in formatSegmentPlan's form; empty for a module
    # without a unit.
    segment_plan: str
    devices: int
    arguments: list
    # The unit's operator on the global inputs, in numpy.
    reference: Callable
    # The collective kinds (exported_collective_kinds) the export must and must
    # not contain.
    exports: tuple = ()
    excludes: tuple = ()
    # Maps the random inputs (concrete_inputs) to the ones the case runs on,
    # for an operator whose results need inputs in some range.
    prepare: Callable = lambda *inputs: list(inputs)
    # The bound of integer arguments, as for Workload.
    index_bound: int = 0


# The plan of the scan_block_held cases: the block rule, holding the blocks'
# two top digits, one per mesh axis, in the segment of the blocks and their
# combine; the exclusive scan of the totals holds nothing.
SCAN_BLOCK_HELD_PLAN = "block,base,base,base,base,base,base|0,4;-,-"


def near_identity_maps(x):
    """`x` with each row's a (column 0) moved near 1, so that the products of
    the a's along the scan stay of order 1 and are compared at every row."""
    x = x.copy()
    x[:, 0] = 1 + 0.1 * x[:, 0]
    return [x]


PLANNED_UNITS = {
    # A sort, a swap, a relayout and a bitonic merge, both segments holding the
    # top digit: the relayout moves nothing, and the swap's base case gathers
    # its partner half over the mesh axis.
    "sort_swap_held": PlannedUnit(
        SORT_UNIT,
        "b1,base,b2-break,base,base,base|0;0",
        2,
        [((8,), jnp.float32)],
        lambda x: (np.sort(x),),
        exports=("all_gather",),
    ),
    # The stencil with dimension 0's middle digits held: each side's halo is
    # a shift over both axes, the carry crossing axis 0, the received slabs
    # move one local block along at the group's ends, and nothing is gathered.
    "stencil_held_dimension": PlannedUnit(
        STENCIL_UNIT,
        "",
        4,
        [((32, 8), jnp.float32), ((3, 3), jnp.float32)],
        lambda data, kernel: (stencil_reference(data, kernel),),
        exports=("collective_permute",),
        excludes=("all_gather",),
    ),
    # A rotate by 1 along the held dimension: each block's last element is
    # the next block's first, from the device after in the group, and the
    # last device's received elements move one local block earlier, block
    # 0's wrapping to the end.
    "rotate_held_forward": PlannedUnit(
        ROTATE_UNIT.replace("AMOUNT", "1"),
        "",
        4,
        [((8, 32), jnp.float32)],
        lambda x: (np.roll(x, -1, axis=1),),
        exports=("collective_permute",),
        excludes=("all_gather",),
    ),
    # A rotate by N - 1, one element the other way: each block's first
    # element is the previous block's last, from the device before.
    "rotate_held_backward": PlannedUnit(
        ROTATE_UNIT.replace("AMOUNT", "31"),
        "",
        4,
        [((8, 32), jnp.float32)],
        lambda x: (np.roll(x, 1, axis=1),),
        exports=("collective_permute",),
        excludes=("all_gather",),
    ),
    # The scan held over both mesh axes through its block rule, the
    # exclusive scan of the totals unheld: the totals are gathered, and the
    # combine reads the sliced exclusive totals beside the blocks. Under add
    # the second dimension is a batch.
    "scan_block_held_add": PlannedUnit(
        SCAN_UNIT.format(monoid="add"),
        SCAN_BLOCK_HELD_PLAN,
        4,
        [((32, 2), jnp.float32)],
        lambda x: (np.cumsum(x.astype(np.float64), axis=0),),
        exports=("all_gather",),
    ),
    # The same under affine, whose pair dimension every term reads whole and
    # whose combine composes in order, so swapped operands or blocks change
    # the result.
    "scan_block_held_affine": PlannedUnit(
        SCAN_UNIT.format(monoid="affine"),
        SCAN_BLOCK_HELD_PLAN,
        4,
        [((32, 2), jnp.float32)],
        lambda x: (affine_scan_reference(x),),
        exports=("all_gather",),
        prepare=near_identity_maps,
    ),
    # The gather with its rows held contiguously, x major: each device gathers
    # the indices it owns, selects 0 for the others, and the edge sums.
    "gather_held_rows": PlannedUnit(
        gather_unit("xyab"),
        "",
        16,
        [((64, 8), jnp.float32), ((32, 1), jnp.int32)],
        lambda table, ids: (table[ids[:, 0]],),
        exports=("all_reduce",),
        index_bound=64,
    ),
    # The same with the rows strided, a device-local digit between the mesh
    # digits, so each device owns 2 blocks of 2 rows.
    "gather_held_rows_strided": PlannedUnit(
        gather_unit("xayb"),
        "",
        16,
        [((64, 8), jnp.float32), ((32, 1), jnp.int32)],
        lambda table, ids: (table[ids[:, 0]],),
        exports=("all_reduce",),
        index_bound=64,
    ),
    # The scatter-add with its edges held: the device at coordinate 0 on both
    # mesh axes adds its updates into the table, the others into -0.0, and the
    # edge sums, so the non-zero table is counted once.
    "scatter_add_held_edges": PlannedUnit(
        SCATTER_UNIT,
        "",
        16,
        [((64, 8), jnp.float32), ((32, 1), jnp.int32), ((32, 8), jnp.float32)],
        lambda table, ids, updates: (jnp.asarray(table).at[ids[:, 0]].add(updates),),
        exports=("all_reduce",),
        index_bound=64,
    ),
    # A layer of a stack and a strided column window of a matrix, each with
    # its sliced dimension held: each device slices its own tile, selects 0
    # where it doesn't own the window, and the edge sums, so only the window
    # moves.
    "slice_held_window": PlannedUnit(
        SLICE_UNIT,
        "",
        16,
        [((32, 4, 8), jnp.float32), ((8, 32), jnp.float32)],
        lambda stack, matrix: (stack[13:14], matrix[1:7, 2:14:3]),
        exports=("all_reduce",),
        excludes=("all_gather", "all_to_all", "collective_permute"),
    ),
}


# A sort of 8 along dimension 0 of an 8x4 tensor, batched by 4 along dimension
# 1, as one derivation unit on a mesh of one axis of 2 that holds the sorted
# dimension's top digit. Under the plan of "sort_swap_held" its terms are the
# sort (0), the swap (1), a relayout that moves nothing (2) and the merge (3);
# the swap's output holds the batch's major digit as dimension 3, on which it
# is chunked.
BATCHED_SORT_UNIT = """
!p0 = !distributed.physical_comm_axis<2, 1>
!l4 = !distributed.device_local_axis<4>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%f0 = axis.factor %p0 : !p0 <2, 1>
%held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
%l1 = distributed.DeviceLocalAxis 4 : <4>
%f1 = axis.factor %l1 : !l4 <4, 1>
%local = axis.product (%f1 : !axis.axis_factor<!l4, 4, 1>)
%lb = distributed.DeviceLocalAxis 4 : <4>
%fb = axis.factor %lb : !l4 <4, 1>
%batch = axis.product (%fb : !axis.axis_factor<!l4, 4, 1>)
%whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!l4, 4, 1>)
"distributed.DistributedFunction"(%whole, %batch, %whole, %batch) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<8x4xf32>) -> tensor<8x4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%g: tensor<8x4xf32>):
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<8>, %batch : !axis.factor_group<4>) : tensor<8x4xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<4>, %batch : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %t = distributed.Term "sort"(%arg0) roles <([i, j])->([i, j]) {i=8, j=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%t : tensor<8x4xf32>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 1, run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<8>, %batch : !axis.factor_group<4>) : tensor<1x1xf32> -> tensor<8x4xf32>
  distributed.DistributedYield (%y : tensor<8x4xf32>)
}) : (!axis.factor_group<8>, !axis.factor_group<4>, !axis.factor_group<8>, !axis.factor_group<4>) -> ()
}
"""

# An 8-point fft batched by 4 as one derivation unit on a mesh of two axes of
# 2: the input is local, and the output's transformed dimension ends held by
# both mesh axes. Under its plan the terms are a dft (0), a twiddle (1), a
# relayout that moves nothing (2), a dft (3), a twiddle (4), a relayout edge
# that slices the mesh's digits off (5) and a dft (6). Two runs are chunked on
# the batch's major digit: the first dft and twiddle, and the edge and the
# last dft.
DFT_UNIT = """
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
!l4 = !distributed.device_local_axis<4>
module {
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
%mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
%l0 = distributed.DeviceLocalAxis 4 : <4>
%f0 = axis.factor %l0 : !l4 <4, 1>
%s0 = axis.product (%f0 : !axis.axis_factor<!l4, 4, 1>)
%l1 = distributed.DeviceLocalAxis 2 : <2>
%f1 = axis.factor %l1 : !l2 <2, 1>
%s1 = axis.product (%f1 : !axis.axis_factor<!l2, 2, 1>)
%l2 = distributed.DeviceLocalAxis 2 : <2>
%f2 = axis.factor %l2 : !l2 <2, 1>
%s2 = axis.product (%f2 : !axis.axis_factor<!l2, 2, 1>)
%l3 = distributed.DeviceLocalAxis 2 : <2>
%f3 = axis.factor %l3 : !l2 <2, 1>
%s3 = axis.product (%f3 : !axis.axis_factor<!l2, 2, 1>)
%l4 = distributed.DeviceLocalAxis 2 : <2>
%f4 = axis.factor %l4 : !l2 <2, 1>
%s4 = axis.product (%f4 : !axis.axis_factor<!l2, 2, 1>)
%f5 = axis.factor %mesh#0 : !p0 <2, 1>
%f6 = axis.factor %mesh#1 : !p1 <2, 1>
%s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
%in1 = axis.product (%f1 : !axis.axis_factor<!l2, 2, 1>, %f2 : !axis.axis_factor<!l2, 2, 1>, %f3 : !axis.axis_factor<!l2, 2, 1>)
%out1 = axis.product (%f4 : !axis.axis_factor<!l2, 2, 1>, %f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
"distributed.DistributedFunction"(%s0, %in1, %s0, %out1) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%g: tensor<4x8xcomplex<f32>>):
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<4>, %in1 : !axis.factor_group<8>) : tensor<4x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}, {term = 1, run = 0, dimension = 2, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}, {term = 5, run = 1, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}, {term = 6, run = 1, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 1, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  distributed.DistributedYield (%r : tensor<4x8xcomplex<f32>>)
}) : (!axis.factor_group<4>, !axis.factor_group<8>, !axis.factor_group<4>, !axis.factor_group<8>) -> ()
}
"""

# Two ordinary kernels on a 2x8 tensor and the all-gather between them, on a
# mesh of one axis of 2 that holds dimension 0 until the edge gathers it. All
# three are one run chunked in 2 along dimension 1, the consumer in a later
# stage than the producer and the edge.
EDGE_PROGRAM = """
!p0 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
!l8 = !distributed.device_local_axis<8>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
%p = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%fp = axis.factor %p : !p0 <2, 1>
%held = axis.product (%fp : !axis.axis_factor<!p0, 2, 1>)
%l8 = distributed.DeviceLocalAxis 8 : <8>
%f8 = axis.factor %l8 : !l8 <8, 1>
%local8 = axis.product (%f8 : !axis.axis_factor<!l8, 8, 1>)
%lg = distributed.DeviceLocalAxis 2 : <2>
%fg = axis.factor %lg : !l2 <2, 1>
%gathered = axis.product (%fg : !axis.axis_factor<!l2, 2, 1>)
%mesh_in = axis.product (%fp : !axis.axis_factor<!p0, 2, 1>, %f8 : !axis.axis_factor<!l8, 8, 1>)
%mesh_out = axis.product (%fg : !axis.axis_factor<!l2, 2, 1>, %f8 : !axis.axis_factor<!l8, 8, 1>)
%map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
"distributed.DistributedFunction"(%held, %local8, %gathered, %local8) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<2x8xf32>) -> tensor<2x8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%g: tensor<2x8xf32>):
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.sine %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %h = distributed.Collective %a : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %b = distributed.DistributedKernel (%e : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
  distributed.DistributedYield (%r : tensor<2x8xf32>)
}) : (!axis.factor_group<2>, !axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<8>) -> ()
}
"""


# EDGE_PROGRAM on a 2x12 tensor whose dimension 1 is the device-local factors
# 3·4, with the producer adding an iota along dimension 1, so it reads its
# chunk coordinate. The producer and the all-gather run in 6 chunks, the 3
# whole and the major 2 of the 4: two chunk-axis digits of unlike extents, so
# a swapped decode order changes the result. The consumer runs in 3, reading
# each chunk through a join of two.
DIGIT_GROUP_EDGE_PROGRAM = """
!p0 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
!l12 = !distributed.device_local_axis<12>
module {
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
%p = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%fp = axis.factor %p : !p0 <2, 1>
%held = axis.product (%fp : !axis.axis_factor<!p0, 2, 1>)
%l12 = distributed.DeviceLocalAxis 12 : <12>
%f3 = axis.factor %l12 : !l12 <3, 4>
%f4 = axis.factor %l12 : !l12 <4, 1>
%s3 = axis.product (%f3 : !axis.axis_factor<!l12, 3, 4>)
%s4 = axis.product (%f4 : !axis.axis_factor<!l12, 4, 1>)
%local12 = axis.product (%f3 : !axis.axis_factor<!l12, 3, 4>, %f4 : !axis.axis_factor<!l12, 4, 1>)
%lg = distributed.DeviceLocalAxis 2 : <2>
%fg = axis.factor %lg : !l2 <2, 1>
%gathered = axis.product (%fg : !axis.axis_factor<!l2, 2, 1>)
%mesh_in = axis.product (%fp : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!l12, 3, 4>, %f4 : !axis.axis_factor<!l12, 4, 1>)
%mesh_out = axis.product (%fg : !axis.axis_factor<!l2, 2, 1>, %f3 : !axis.axis_factor<!l12, 3, 4>, %f4 : !axis.axis_factor<!l12, 4, 1>)
%map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<24>] [!axis.factor_group<24>]
"distributed.DistributedFunction"(%held, %local12, %gathered, %local12) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<2x12xf32>) -> tensor<2x12xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, sym_name = "main"}> ({
^bb0(%g: tensor<2x12xf32>):
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local12 : !axis.factor_group<12>) : tensor<2x12xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<2x12xf32>):
    %c = stablehlo.iota dim = 1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x12xf32>
    %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x12xf32>
    distributed.DistributedYield (%s : tensor<2x12xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3, 2>, stage = 0, position = 0}}
  %h = distributed.Collective %a : tensor<1x1xf32> on %mesh_in : <24> to tensor<1x1xf32> on %mesh_out : <24> reduces () maps %map : !axis.map
  %e = distributed.Await %h {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3, 2>, stage = 0, position = 1}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %b = distributed.DistributedKernel (%e : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<2x12xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x12xf32>
    distributed.DistributedYield (%s : tensor<2x12xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%gathered : !axis.factor_group<2>, %local12 : !axis.factor_group<12>) : tensor<1x1xf32> -> tensor<2x12xf32>
  distributed.DistributedYield (%r : tensor<2x12xf32>)
}) : (!axis.factor_group<2>, !axis.factor_group<12>, !axis.factor_group<2>, !axis.factor_group<12>) -> ()
}
"""


def without_chunks(module):
    """`module` with its distributed.chunk attributes removed: a unit's list
    of per-term items and a kernel's or edge's own item."""
    module = re.sub(r", distributed\.chunk = \[[^\]]*\]", "", module)
    return re.sub(r" \{distributed\.chunk = \{[^}]*\}\}", "", module)


# Modules whose items carry hand-written distributed.chunk attributes, each
# lowered from its given plan (none for a module without a unit).
CHUNKED_PROGRAMS = {
    # A sort unit's held swap chunked on a batch digit: each chunk gathers its
    # own partner half.
    "sort_swap_held_batch_chunks": PlannedUnit(
        BATCHED_SORT_UNIT,
        "b1,base,b2-break,base,base,base|0;0",
        2,
        [((8, 4), jnp.float32)],
        lambda x: (np.sort(x, axis=0),),
    ),
    # A dft unit with two chunked runs on its batch, one through a relayout
    # edge.
    "dft_batch_chunks": PlannedUnit(
        DFT_UNIT,
        "block,base,base,base,block,base,base,base,base|-,-;-,-;4,5",
        4,
        [((4, 8), jnp.complex64)],
        lambda x: (np.fft.fft(x, axis=1),),
    ),
    # Two ordinary kernels and the all-gather between them, chunked as one run.
    "kernels_and_edge_chunks": PlannedUnit(
        EDGE_PROGRAM,
        "",
        2,
        [((2, 8), jnp.float32)],
        lambda x: (np.sin(x) ** 2,),
    ),
    # The same run over two chunk digits of unlike extents, 3 and 2, the
    # producer reading its chunk coordinate; the consumer regroups the 6
    # chunks into 3.
    "kernels_and_edge_digit_group_chunks": PlannedUnit(
        DIGIT_GROUP_EDGE_PROGRAM,
        "",
        2,
        [((2, 12), jnp.float32)],
        lambda x: ((x + np.arange(12, dtype=np.float32)) ** 2,),
    ),
}


def lower_from_plan(module, segment_plan):
    """Lowers bound distributed IR that declares its own mesh, its units from
    `segment_plan`, and exports it."""
    return run_through_cli_pipeline(
        module,
        lambda _: [
            "--mlir-print-op-on-diagnostic=false",
            f"--distributed-search-lowering-pipeline=segment-plan={segment_plan}",
            "--distributed-to-stablehlo",
        ],
        "",
    )


class DistributedNumericsTest(parameterized.TestCase):
    @parameterized.named_parameters(
        (f"{workload}_{mesh}", workload, mesh)
        for workload in WORKLOADS
        for mesh in MESHES
    )
    def test_matches_unsharded_reference(self, workload_name, mesh_name):
        workload = WORKLOADS[workload_name]
        text = export_workload(workload)
        frozen = workload.argument_specs is not None
        if frozen:
            # Every declared layout reaches main, where the pipeline freezes it.
            self.assertEqual(
                main_signature(text).count("sdy.sharding = "),
                len(workload.argument_specs) + len(workload.result_specs),
            )
        dump_dir = os.environ.get("DISTRIBUTED_NUMERICS_DUMP_DIR")

        export = run_through_cli_pipeline(
            text,
            lambda path: build_export_pipeline_argv(path),
            MESHES[mesh_name],
            dump_dir=dump_dir,
            dump_name=f"{workload_name}_{mesh_name}.export.mlir",
        )
        kinds = exported_collective_kinds(export)
        print(f"{workload_name} ({mesh_name}): exported {kinds or 'no communication'}")
        if frozen and workload.expects_communication:
            self.assertTrue(kinds, "a frozen boundary exported no communication")

        inputs = concrete_inputs(workload.arguments, workload.index_bound)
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

    @parameterized.named_parameters((name, name) for name in RANK_ARGUMENT_WORKLOADS)
    def test_rank_argument_matches_reference(self, workload_name):
        """The export with its partition_ids replaced by a rank argument, which
        run_exported feeds, computes what the reference does."""
        workload = WORKLOADS[workload_name]
        text = export_workload(workload)
        mesh = MESHES["default_costs"]
        export = run_through_cli_pipeline(
            text,
            lambda path: build_export_pipeline_argv(path, rank_argument=True),
            mesh,
        )
        self.assertIsNotNone(
            device_rank_argument_index(export),
            "the export reads no partition_id, so the case doesn't test the rank",
        )
        self.assertNotIn("stablehlo.partition_id", export)

        inputs = concrete_inputs(workload.arguments, workload.index_bound)
        expected = run_reference(
            run_through_cli_pipeline(text, build_reference_pipeline_argv, mesh),
            inputs,
        )
        actual = run_exported(export, inputs)
        assert_all_close(actual, expected, TOLERANCE, TOLERANCE)

    @parameterized.named_parameters((name, name) for name in PLANNED_UNITS)
    def test_planned_unit_matches_reference(self, name):
        unit = PLANNED_UNITS[name]
        export = lower_from_plan(unit.module, unit.segment_plan)
        # The unit's base cases communicate as the case says, so a lowering
        # that moved nothing, or moved it another way, fails here.
        kinds = exported_collective_kinds(export)
        for kind in unit.exports:
            self.assertIn(kind, kinds)
        for kind in unit.excludes:
            self.assertNotIn(kind, kinds)
        inputs = unit.prepare(*concrete_inputs(unit.arguments, unit.index_bound))
        expected = [np.asarray(x) for x in unit.reference(*inputs)]
        actual = run_exported(export, inputs, num_devices=unit.devices)
        assert_all_close(actual, expected, TOLERANCE, TOLERANCE)

    @parameterized.named_parameters((name, name) for name in CHUNKED_PROGRAMS)
    def test_chunked_lowering_matches_unchunked(self, name):
        program = CHUNKED_PROGRAMS[name]
        unchunked_module = without_chunks(program.module)
        self.assertNotIn("distributed.chunk", unchunked_module)
        chunked = lower_from_plan(program.module, program.segment_plan)
        unchunked = lower_from_plan(unchunked_module, program.segment_plan)
        # Every case joins a chunked tile that something reads whole, which the
        # unchunked lowering has no concatenate for.
        joins = r"\bstablehlo\.concatenate\b"
        self.assertGreater(
            len(re.findall(joins, chunked)),
            len(re.findall(joins, unchunked)),
            "the chunked lowering joins no chunks",
        )
        inputs = concrete_inputs(program.arguments)
        expected = [np.asarray(x) for x in program.reference(*inputs)]
        actual = run_exported(chunked, inputs, num_devices=program.devices)
        assert_all_close(
            actual,
            run_exported(unchunked, inputs, num_devices=program.devices),
            TOLERANCE,
            TOLERANCE,
            context="Chunked against unchunked.",
        )
        assert_all_close(
            actual, expected, TOLERANCE, TOLERANCE, context="Chunked against numpy."
        )


if __name__ == "__main__":
    from test_utils import fix_paths

    fix_paths()
    absltest.main()
