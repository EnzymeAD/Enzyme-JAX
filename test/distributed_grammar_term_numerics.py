"""Single-term numerics of the grammar kinds' base cases.

A grammar term with a TermAssignment goes through distributed-lower-grammar-term,
which lowers it to a per-device program behind a global-shaped XLA entry. The
entry runs on XLA CPU devices from the global input and is compared with the
global operator. The kind under test, `test_scale`, multiplies each element by
one plus its global flat index, so a wrong digit weight, device coordinate or
local order of any dimension changes the values. Outputs expose every replica's
copy (`expose-replicas`), so a result that is wrong on only some devices of a
replica group is compared too.

Each case is also run with a deliberately broken lowering (`mutate=lowering`) to
check that the comparison fails on it, and `test_negate`'s hand-written parts
are checked against its lowering.
"""

import numpy as np
from absl.testing import absltest, parameterized

import jax

from distributed_test_utils import (
    assert_all_close,
    run_exported,
    run_through_cli_pipeline,
)

# Must precede any use of a jax backend.
jax.config.update("jax_num_cpu_devices", 16)

TOLERANCE = 1e-6


def physical_mesh(*axes):
    """A PhysicalMesh config whose axes are (extent, id stride) pairs."""
    types = ", ".join(f"!distributed.physical_comm_axis<{e}, {s}>" for e, s in axes)
    return f'distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [{types}]'


def array_attr(*values):
    if not values:
        return "array<i64>"
    return f"array<i64: {', '.join(map(str, values))}>"


def tensor_attr(dims, layout, local=None):
    text = (
        f"dims = [{', '.join(array_attr(*d) for d in dims)}], "
        f"layout = [{', '.join(array_attr(*(p or ())) for p in layout)}]"
    )
    if local is not None:
        flattened = [[x for place in dim for x in place] for dim in local]
        text += f", local = [{', '.join(array_attr(*f) for f in flattened)}]"
    return "{" + text + "}"


def term_module(dims, digits, layout, local=None, kind="test_scale"):
    """A module holding one term of `kind` on a tensor with digit extents
    `dims` per dimension, assigned identically on its input and output."""
    shape = [int(np.prod(d)) for d in dims]
    sizes = sorted(set(shape))
    lines = []
    for n in sizes:
        lines.append(f"!a{n} = !distributed.logical_mesh_axis<{n}>")
        lines.append(f"!f{n} = !axis.axis_factor<!a{n}, {n}, 1>")
    lines.append(
        "func.func @term(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {"
    )
    for d, n in enumerate(shape):
        lines += [
            f"  %a{d} = distributed.LogicalMeshAxes {n} : !a{n}",
            f"  %f{d} = axis.factor %a{d} : !distributed.logical_mesh_axis<{n}><{n}, 1>",
            f"  %p{d} = axis.product(%f{d} : !f{n})",
        ]
    factors = ", ".join(f"%f{d} : !f{n}" for d, n in enumerate(shape))
    products = ", ".join(
        f"%p{d} : !axis.factor_group<{n}>" for d, n in enumerate(shape)
    )
    letters = ", ".join("ijklmn"[d] for d in range(len(shape)))
    extents = ", ".join(f"{'ijklmn'[d]}={n}" for d, n in enumerate(shape))
    tensor = tensor_attr(dims, layout, local)
    assignment = (
        "{mesh = @physical_mesh, "
        f"digits = [{', '.join(array_attr(*d) for d in digits)}], "
        f"inputs = [{tensor}], outputs = [{tensor}]}}"
    )
    lines += [
        f"  %x = distributed.Tensor axes({factors}) : !distributed.tensor<f32>",
        f'  %t = distributed.GrammarTerm "{kind}"(%x) axes({products}) '
        f"roles <([{letters}])->([{letters}]) {{{extents}}}> "
        f"{{distributed.term_assignment = {assignment}}} "
        ": (!distributed.tensor<f32>) -> !distributed.term_output",
        f"  %y = distributed.Tensor of %t axes({factors}) : !distributed.tensor<f32>",
        "  return %y : !distributed.tensor<f32>",
        "}",
    ]
    return "\n".join(lines), shape


def lower_term(text, mesh, options=""):
    return run_through_cli_pipeline(
        text,
        lambda path: [
            "--mlir-print-op-on-diagnostic=false",
            f"--insert-physical-mesh=configuration-file={path}",
            f"--distributed-lower-grammar-term={options}",
        ],
        mesh,
    )


def reference(x):
    """The global operator of test_scale: each element scaled by 1 plus its flat
    index. Exact in f32 below 2**24 elements."""
    return x * (1.0 + np.arange(x.size, dtype=np.float32)).reshape(x.shape)


def replica_count(spec):
    """The number of devices holding each element: the extents of the mesh
    digits that no dimension holds."""
    return int(
        np.prod([d[2] for d, held in zip(spec["digits"], spec["layout"]) if not held])
    )


MESH_4 = (physical_mesh((2, 2), (2, 1)), 4)
MESH_8 = (physical_mesh((2, 4), (4, 1)), 8)
MESH_16 = (physical_mesh((4, 4), (4, 1)), 16)
# Digits of the 4-device mesh: one per axis.
DIGITS_4 = [(0, 1, 2), (1, 1, 2)]
# The 8-device mesh splits its second axis into two digits, major-first.
DIGITS_8 = [(0, 1, 2), (1, 2, 2), (1, 1, 2)]
DIGITS_16 = [(0, 1, 4), (1, 1, 4)]

CASES = {
    # Each mesh digit holds the major digit of one dimension.
    "held_major_4": (MESH_4, dict(
        dims=[[2, 4], [2, 2]], digits=DIGITS_4, layout=[(0, 0), (1, 0)])),
    # The held digit is minor to a local digit of its dimension: a strided tile.
    "held_minor_4": (MESH_4, dict(
        dims=[[4, 2], [2, 4]], digits=DIGITS_4, layout=[(0, 1), (1, 0)])),
    # The local digits are placed on swapped local dimensions.
    "local_order_4": (MESH_4, dict(
        dims=[[2, 4], [2, 2]], digits=DIGITS_4, layout=[(0, 0), (1, 0)],
        local=[[(1, 1)], [(0, 1)]])),
    # One local dimension holds both dimensions' local digits.
    "local_merged_4": (MESH_4, dict(
        dims=[[2, 4], [2, 2]], digits=DIGITS_4, layout=[(0, 0), (1, 0)],
        local=[[(1, 1), (0, 1)], []])),
    # Local digits of one dimension merged major-first in their natural order,
    # followed by the other dimension's digit.
    "local_merged_major_4": (MESH_4, dict(
        dims=[[2, 4], [2, 2]], digits=DIGITS_4, layout=[(0, 0), (1, 0)],
        local=[[(0, 1), (1, 1)], []])),
    # A local dimension lists two digits of one dimension against their order.
    "local_reversed_4": (MESH_4, dict(
        dims=[[2, 2, 4], [2, 2]], digits=DIGITS_4, layout=[(0, 1), (1, 0)],
        local=[[(0, 2), (0, 0)], [(1, 1)]])),
    # A local dimension mixes digits of both dimensions, out of order.
    "local_split_4": (MESH_4, dict(
        dims=[[2, 2, 2], [2, 2]], digits=DIGITS_4, layout=[(0, 1), (1, 0)],
        local=[[(1, 1), (0, 2)], [(0, 0)]])),
    # A mesh digit no dimension holds: the tensor is replicated over it.
    "replicated_digit_4": (MESH_4, dict(
        dims=[[2, 4], [8]], digits=DIGITS_4, layout=[(0, 0), None])),
    # Three held digits, two on one dimension.
    "held_pair_8": (MESH_8, dict(
        dims=[[2, 2, 4], [2, 4]], digits=DIGITS_8, layout=[(0, 0), (0, 1), (1, 0)])),
    # Mesh digits held in the opposite order to the mesh's.
    "held_swapped_8": (MESH_8, dict(
        dims=[[2, 2, 4], [2, 4]], digits=DIGITS_8, layout=[(1, 0), (0, 1), (0, 0)])),
    "held_16": (MESH_16, dict(
        dims=[[4, 4], [4, 2]], digits=DIGITS_16, layout=[(0, 0), (1, 0)])),
}  # fmt: skip


class GrammarTermNumericsTest(parameterized.TestCase):
    def run_case(self, name, options=""):
        (mesh, devices), spec = CASES[name]
        text, shape = term_module(**spec)
        export = lower_term(text, mesh, "expose-replicas " + options)
        x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
        expected = reference(x)
        replicas = replica_count(spec)
        if replicas > 1:
            expected = np.broadcast_to(expected, (replicas,) + expected.shape)
        return run_exported(export, [x], num_devices=devices), expected

    @parameterized.parameters(*CASES)
    def test_matches_global_operator(self, name):
        actual, expected = self.run_case(name)
        assert_all_close(actual, [expected], TOLERANCE, TOLERANCE)

    @parameterized.parameters(*CASES)
    def test_broken_lowering_is_caught(self, name):
        actual, expected = self.run_case(name, "mutate=lowering")
        with self.assertRaisesRegex(AssertionError, "max abs error"):
            assert_all_close(actual, [expected], TOLERANCE, TOLERANCE)

    @parameterized.parameters(*CASES)
    def test_parts_match_lowering(self, name):
        (mesh, _), spec = CASES[name]
        lower_term(term_module(**spec, kind="test_negate")[0], mesh, "check-parts")


if __name__ == "__main__":
    from test_utils import fix_paths

    fix_paths()
    absltest.main()
