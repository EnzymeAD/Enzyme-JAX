"""Single-term numerics of the grammar kinds' base cases.

A grammar term with a TermAssignment goes through distributed-lower-grammar-term,
which lowers it to a per-device program behind a global-shaped XLA entry. The
entry runs on XLA CPU devices from the global input and is compared with the
global operator, computed with numpy. The kinds under test are:

- `scale` (`test_scale`): multiplies each element by one plus its global flat
  index, so a wrong digit weight, device coordinate or local order of any
  dimension changes the values;
- `dft`: a complex FFT or IFFT over the transformed dimensions;
- `twiddle`: multiplies the element at (a, b) by w^(a*b);
- `relayout`: the identity on values, from one layout to another, so the
  collectives its lowering emits (lowered to StableHLO with `lower-collectives`)
  must move every element to where the output layout holds it;
- `srt_swap` with its swapped digit held, whose base case all-gathers the
  partner half;
- `stencil` with a held digit, whose base case shifts halo slabs between
  neighbouring blocks.

`srt_swap` and `stencil` are lowered with `lower-collectives` too.

Outputs expose every replica's copy (`expose-replicas`), so a result that is
wrong on only some devices of a replica group is compared too.

Each case is also run with a deliberately broken lowering (`mutate=lowering`) to
check that the comparison fails on it, and, where its kind has parts, they are
checked against its lowering (`check-parts`). `test_scale` has no parts, so the
parts check runs on `test_negate` over the same assignment; `srt_swap` and
`stencil` have none.

Cases are named `<kind>_<case>_<devices>`. To run only the 4- and 8-device cases:

  bazel test //test:distributed_grammar_term_numerics --compilation_mode=dbg \\
      --test_filter='*_[48]'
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


def physical_mesh(*axes):
    """A PhysicalMesh config whose axes are (extent, id stride) pairs."""
    types = ", ".join(f"!distributed.physical_comm_axis<{e}, {s}>" for e, s in axes)
    return f'distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [{types}]'


def array_attr(*values):
    if not values:
        return "array<i64>"
    return f"array<i64: {', '.join(map(str, values))}>"


def tensor_attr(spec):
    """A tensor assignment from {dims, layout, local (optional)}."""
    text = (
        f"dims = [{', '.join(array_attr(*d) for d in spec['dims'])}], "
        f"layout = [{', '.join(array_attr(*(p or ())) for p in spec['layout'])}]"
    )
    local = spec.get("local")
    if local is not None:
        flattened = [[x for place in dim for x in place] for dim in local]
        text += f", local = [{', '.join(array_attr(*f) for f in flattened)}]"
    return "{" + text + "}"


def global_shape(spec):
    return [int(np.prod(d)) for d in spec["dims"]]


# A letter names a dimension's operator axis, and a letter on both sides is the
# same axis. By default each input dimension gets a letter, reused on the output.
# A case's letters can be any names; term_module renames them to the term's order.
LETTERS = "ijklmn"


def case_inputs(case):
    """The case's input specs: `inputs` for a term of several inputs, otherwise
    its one `input`."""
    return case.get("inputs", [case["input"]])


def case_roles(case):
    """The letters of each input's dimensions, one list per input, and of the
    output's dimensions. A case with one `input` writes its input's letters in
    `roles` as a single flat list."""
    default = list(LETTERS[: len(case["input"]["dims"])])
    letters_in, letters_out = case.get("roles", (default, default))
    if "inputs" not in case:
        letters_in = [letters_in]
    return letters_in, letters_out


def term_module(case, kind):
    """A module holding one term of `kind` with the case's roles, params and
    assignment."""
    element = case["element"]
    inputs = case_inputs(case)
    letters_in, letters_out = case_roles(case)
    # Axes are named i, j, ... in order of first appearance.
    names = {}
    for letter in [l for letters in letters_in for l in letters] + letters_out:
        names.setdefault(letter, LETTERS[len(names)])
    in_letters = [[names[l] for l in letters] for letters in letters_in]
    out_letters = [names[l] for l in letters_out]
    extents = {}
    sides = list(zip(in_letters, inputs, strict=True)) + [(out_letters, case["output"])]
    for letters, spec in sides:
        for letter, size in zip(letters, global_shape(spec), strict=True):
            assert extents.setdefault(letter, size) == size, letter
    tensor_type = f"!distributed.tensor<{element}>"
    lines = []
    for n in sorted(set(extents.values())):
        lines.append(f"!a{n} = !distributed.logical_mesh_axis<{n}>")
        lines.append(f"!f{n} = !axis.axis_factor<!a{n}, {n}, 1>")
    lines.append(f"func.func @term(%arg: {tensor_type}) -> {tensor_type} {{")
    for letter, n in extents.items():
        lines += [
            f"  %a{letter} = distributed.LogicalMeshAxes {n} : !a{n}",
            f"  %f{letter} = axis.factor %a{letter} : "
            f"!distributed.logical_mesh_axis<{n}><{n}, 1>",
            f"  %p{letter} = axis.product(%f{letter} : !f{n})",
        ]

    def factors(letters):
        return ", ".join(f"%f{l} : !f{extents[l]}" for l in letters)

    def bracketed(letters):
        return f"[{', '.join(letters)}]"

    products = ", ".join(f"%p{l} : !axis.factor_group<{n}>" for l, n in extents.items())
    roles = (
        f"<({', '.join(bracketed(letters) for letters in in_letters)})"
        f"->({bracketed(out_letters)}) "
        f"{{{', '.join(f'{l}={n}' for l, n in extents.items())}}}>"
    )
    params = ""
    if case.get("params"):
        params = (
            " params {"
            + ", ".join(f"{k} = {v}" for k, v in case["params"].items())
            + "}"
        )
    assignment = (
        "{mesh = @physical_mesh, "
        f"digits = [{', '.join(array_attr(*d) for d in case['digits'])}], "
        f"inputs = [{', '.join(tensor_attr(spec) for spec in inputs)}], "
        f"outputs = [{tensor_attr(case['output'])}]}}"
    )
    operands = [f"%x{index}" for index in range(len(inputs))]
    for operand, letters in zip(operands, in_letters, strict=True):
        lines.append(
            f"  {operand} = distributed.Tensor axes({factors(letters)}) : "
            f"{tensor_type}"
        )
    operand_types = ", ".join([tensor_type] * len(inputs))
    lines += [
        f'  %t = distributed.GrammarTerm "{kind}"({", ".join(operands)}) '
        f"axes({products}) roles {roles}{params} "
        f"{{distributed.term_assignment = {assignment}}} "
        f": ({operand_types}) -> !distributed.term_output",
        f"  %y = distributed.Tensor of %t axes({factors(out_letters)}) : {tensor_type}",
        f"  return %y : {tensor_type}",
        "}",
    ]
    return "\n".join(lines)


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


def scale_reference(case, x):
    """The global operator of test_scale: each element scaled by 1 plus its flat
    index. Exact in f32 below 2**24 elements."""
    return x * (1.0 + np.arange(x.size, dtype=np.float32)).reshape(x.shape)


def twiddle_reference(x, inverse=False):
    """x scaled elementwise by w^(a*b), for a and b the indices along dimensions
    0 and 1, where w = exp(-2*pi*i/N) with N = rows * columns, conjugated when
    inverse."""
    rows, columns = x.shape
    sign = 1.0 if inverse else -1.0
    angle = sign * 2.0 * np.pi * np.outer(np.arange(rows), np.arange(columns))
    return x * np.exp(1j * angle / (rows * columns))


def is_inverse(case):
    """Whether the case's `inverse` param is set. The param is written as
    `inverse = true`, or omitted."""
    return case.get("params", {}).get("inverse") == "true"


def twiddle_case_reference(case, x):
    return twiddle_reference(x, inverse=is_inverse(case))


def dft_reference(case, x):
    """The DFT over the input's transformed dimensions (the letters that aren't
    on the output), laid out as the output's dimensions: each batch letter keeps
    its dimension, and the i-th transformed output dimension is the i-th
    transformed input dimension."""
    (in_letters,), out_letters = case_roles(case)
    transformed = [p for p, l in enumerate(in_letters) if l not in out_letters]
    transform = np.fft.ifftn if is_inverse(case) else np.fft.fftn
    result = transform(x, axes=transformed)
    kept = iter(transformed)
    permutation = [
        in_letters.index(l) if l in in_letters else next(kept) for l in out_letters
    ]
    return np.transpose(result, permutation)


def replica_count(case):
    """The number of devices holding each element of the output: the extents of
    the mesh digits that the output holds no digit at."""
    return int(
        np.prod(
            [
                d[2]
                for d, held in zip(case["digits"], case["output"]["layout"])
                if not held
            ]
        )
    )


MESH_4 = (physical_mesh((2, 2), (2, 1)), 4)
MESH_8 = (physical_mesh((2, 4), (4, 1)), 8)
MESH_16 = (physical_mesh((4, 4), (4, 1)), 16)
# Digits of the 4-device mesh: one per axis.
DIGITS_4 = [(0, 1, 2), (1, 1, 2)]
# The 8-device mesh splits its second axis into two digits, major-first.
DIGITS_8 = [(0, 1, 2), (1, 2, 2), (1, 1, 2)]
DIGITS_16 = [(0, 1, 4), (1, 1, 4)]
MESHES = {4: (MESH_4, DIGITS_4), 8: (MESH_8, DIGITS_8), 16: (MESH_16, DIGITS_16)}


def tensor(dims, layout, local=None):
    spec = dict(dims=dims, layout=layout)
    if local is not None:
        spec["local"] = local
    return spec


def make_case(devices, input, output=None, **fields):
    """A case on the mesh of `devices` devices; the output is laid out as the
    input unless given. A term of several inputs also passes all of them as
    `inputs` in `fields`, starting with `input`."""
    (mesh, _), digits = MESHES[devices]
    return dict(
        mesh=mesh,
        devices=devices,
        digits=digits,
        input=input,
        output=input if output is None else output,
        **fields,
    )


def scale_case(devices, **spec):
    return make_case(
        devices, tensor(**spec), kind="test_scale", parts_kind="test_negate",
        element="f32", dtype=np.float32, reference=scale_reference, tolerance=1e-6,
    )  # fmt: skip


# Complex (f32) results are compared at 1e-5, absolute and relative. An FFT of up
# to 64 points accumulates a few f32 roundings per output, about 1e-6 on values
# up to magnitude 8, so the bound leaves about an order of margin. A wrong digit,
# direction or sign changes values by order one.
COMPLEX_TOLERANCE = 1e-5


def dft_case(devices, input, output=None, roles=None, inverse=False):
    fields = {} if roles is None else dict(roles=roles)
    return make_case(
        devices, input, output, kind="dft", parts_kind="dft", element="complex<f32>",
        dtype=np.complex64, reference=dft_reference, tolerance=COMPLEX_TOLERANCE,
        params={"inverse": "true"} if inverse else {}, **fields,
    )  # fmt: skip


def twiddle_case(devices, inverse=False, **spec):
    return make_case(
        devices, tensor(**spec), kind="twiddle", parts_kind="twiddle",
        element="complex<f32>", dtype=np.complex64,
        reference=twiddle_case_reference, tolerance=COMPLEX_TOLERANCE,
        params={"inverse": "true"} if inverse else {},
    )  # fmt: skip


def relayout_reference(case, x):
    return x


def relayout_case(devices, input, output):
    """A relayout of a rank-2 tensor whose sides share no operator axis."""
    return make_case(
        devices, input, output, kind="relayout", parts_kind="relayout",
        element="f32", dtype=np.float32, reference=relayout_reference,
        tolerance=1e-6, roles=(["a", "b"], ["c", "d"]),
        lower_options="lower-collectives",
    )  # fmt: skip


def swap_reference(case, x):
    """A compare-exchange across dimension 0 (extent 2): the position (m, f,
    ...) keeps the minimum of x[0, f, ...] and x[1, f, ...] when m plus the
    flip indices f (dimensions 1 to `flip_dimensions`) plus `descending` is
    even, and the maximum otherwise."""
    params = case.get("params", {})
    flips = int(params.get("flip_dimensions", 0))
    descending = 1 if params.get("descending") == "true" else 0
    minimum, maximum = np.minimum(x[0], x[1]), np.maximum(x[0], x[1])
    parity = sum(np.indices(x.shape)[: 1 + flips]) + descending
    return np.where(parity % 2 == 0, minimum[None], maximum[None])


def swap_case(devices, flips, **spec):
    """A srt_swap whose dimension 0 is the swapped digit and dimensions 1 to
    `flips` are its flip dimensions."""
    return make_case(
        devices, tensor(**spec), kind="srt_swap",
        element="f32", dtype=np.float32, reference=swap_reference,
        tolerance=1e-6, params={"flip_dimensions": flips},
        lower_options="lower-collectives",
    )  # fmt: skip


def stencil_reference(case, u, kernel):
    """The 1-D `u` cross-correlated `steps` times with `kernel` (2 `radius` + 1
    taps), taking u as zero outside the tensor at each step."""
    radius = int(case["params"]["radius"])
    for _ in range(int(case["params"]["steps"])):
        padded = np.pad(u, radius)
        u = sum(kernel[tap] * padded[tap : tap + u.size] for tap in range(kernel.size))
    return u


# Two steps of 3 taps sum 9 products of normal values per output, which f32
# keeps to about 1e-6 error, an order below this tolerance.
STENCIL_TOLERANCE = 1e-5


def stencil_case(devices, data, radius, steps):
    """A 1-D stencil of `radius` applied `steps` times to `data`, with its
    kernel whole on every device."""
    taps = 2 * radius + 1
    _, digits = MESHES[devices]
    kernel = tensor([[taps]], [None] * len(digits))
    return make_case(
        devices, data, inputs=[data, kernel], kind="stencil",
        element="f32", dtype=np.float32,
        reference=stencil_reference, tolerance=STENCIL_TOLERANCE,
        roles=([["i"], ["k"]], ["i"]),
        params={"radius": radius, "steps": steps},
        lower_options="lower-collectives",
    )  # fmt: skip


CASES = {
    # Each mesh digit holds the major digit of one dimension.
    "scale_held_major_4": scale_case(4,
        dims=[[2, 4], [2, 2]], layout=[(0, 0), (1, 0)]),
    # The held digit is minor to a local digit of its dimension: a strided tile.
    "scale_held_minor_4": scale_case(4,
        dims=[[4, 2], [2, 4]], layout=[(0, 1), (1, 0)]),
    # The local digits are placed on swapped local dimensions.
    "scale_local_order_4": scale_case(4,
        dims=[[2, 4], [2, 2]], layout=[(0, 0), (1, 0)],
        local=[[(1, 1)], [(0, 1)]]),
    # One local dimension holds both dimensions' local digits.
    "scale_local_merged_4": scale_case(4,
        dims=[[2, 4], [2, 2]], layout=[(0, 0), (1, 0)],
        local=[[(1, 1), (0, 1)], []]),
    # Local digits of one dimension merged major-first in their natural order,
    # followed by the other dimension's digit.
    "scale_local_merged_major_4": scale_case(4,
        dims=[[2, 4], [2, 2]], layout=[(0, 0), (1, 0)],
        local=[[(0, 1), (1, 1)], []]),
    # A local dimension lists two digits of one dimension against their order.
    "scale_local_reversed_4": scale_case(4,
        dims=[[2, 2, 4], [2, 2]], layout=[(0, 1), (1, 0)],
        local=[[(0, 2), (0, 0)], [(1, 1)]]),
    # A local dimension mixes digits of both dimensions, out of order.
    "scale_local_split_4": scale_case(4,
        dims=[[2, 2, 2], [2, 2]], layout=[(0, 1), (1, 0)],
        local=[[(1, 1), (0, 2)], [(0, 0)]]),
    # A mesh digit no dimension holds: the tensor is replicated over it.
    "scale_replicated_digit_4": scale_case(4,
        dims=[[2, 4], [8]], layout=[(0, 0), None]),
    # Three held digits, two on one dimension.
    "scale_held_pair_8": scale_case(8,
        dims=[[2, 2, 4], [2, 4]], layout=[(0, 0), (0, 1), (1, 0)]),
    # Mesh digits held in the opposite order to the mesh's.
    "scale_held_swapped_8": scale_case(8,
        dims=[[2, 2, 4], [2, 4]], layout=[(1, 0), (0, 1), (0, 0)]),
    "scale_held_16": scale_case(16,
        dims=[[4, 4], [4, 2]], layout=[(0, 0), (1, 0)]),

    # The dft cases name dimensions with roles: a letter on both sides is a
    # batch dimension, the others are transformed and pair up in order.
    # The major digit of a batch dimension is held; the other mesh digit is
    # replicated.
    "dft_batch_major_4": dft_case(4,
        tensor([[2, 4], [8]], [(0, 0), None]), roles=(["b", "j"], ["b", "k"])),
    # The minor digit of a batch dimension held.
    "dft_batch_minor_4": dft_case(4,
        tensor([[4, 2], [8]], [(0, 1), None]), roles=(["b", "j"], ["b", "k"])),
    # Both digits of a batch dimension held, major and minor.
    "dft_batch_both_digits_4": dft_case(4,
        tensor([[2, 2], [8]], [(0, 0), (0, 1)]), roles=(["b", "j"], ["b", "k"])),
    # Two batch dimensions, one mesh digit each.
    "dft_two_batch_4": dft_case(4,
        tensor([[2], [2], [8]], [(0, 0), (1, 0)]),
        roles=(["b", "c", "j"], ["b", "c", "k"])),
    # The transformed dimension is major: the digits must be transposed to the
    # minor position and back.
    "dft_transformed_major_4": dft_case(4,
        tensor([[8], [2, 4]], [(1, 0), None]), roles=(["j", "b"], ["k", "b"])),
    # Two transformed dimensions of several digits each, with a held batch.
    "dft_transformed_2d_4": dft_case(4,
        tensor([[2], [2, 4], [4, 2]], [(0, 0), None]),
        roles=(["b", "j", "l"], ["b", "k", "m"])),
    # The input's local order is not the natural one: the transformed
    # dimension comes before the batch's local digit.
    "dft_input_local_order_4": dft_case(4,
        tensor([[2, 2], [8]], [(0, 0), None], local=[[(1, 0)], [(0, 1)]]),
        tensor([[2, 2], [8]], [(0, 0), None]),
        roles=(["b", "j"], ["b", "k"])),
    # The output's local order differs from the input's.
    "dft_output_local_order_4": dft_case(4,
        tensor([[2, 2], [8]], [(0, 0), None]),
        tensor([[2, 2], [8]], [(0, 0), None], local=[[(1, 0)], [(0, 1)]]),
        roles=(["b", "j"], ["b", "k"])),
    # Both sides in non-natural, different local orders, with a transformed
    # dimension that is not minor on the input.
    "dft_both_local_orders_4": dft_case(4,
        tensor([[2, 2], [2, 4]], [(0, 0), None],
               local=[[(1, 1)], [(0, 1)], [(1, 0)]]),
        tensor([[2, 2], [2, 4]], [(0, 0), None],
               local=[[(1, 0), (1, 1)], [(0, 1)]]),
        roles=(["b", "j"], ["b", "k"])),
    # The output splits the transformed dimension into other digits.
    "dft_output_digits_4": dft_case(4,
        tensor([[2, 2], [2, 4]], [(0, 0), None]),
        tensor([[2, 2], [4, 2]], [(0, 0), None]),
        roles=(["b", "j"], ["b", "k"])),
    # A batch dimension at another position on the output, which holds it at the
    # same digit.
    "dft_batch_position_4": dft_case(4,
        tensor([[2], [4], [8]], [(0, 0), None]),
        tensor([[4], [2], [8]], [(1, 0), None]),
        roles=(["b", "c", "j"], ["c", "b", "k"])),
    # Nothing held: every device computes the whole transform.
    "dft_replicated_4": dft_case(4,
        tensor([[4], [8]], [None, None]), roles=(["b", "j"], ["b", "k"])),
    "dft_inverse_4": dft_case(4,
        tensor([[2, 4], [8]], [(0, 0), None]), roles=(["b", "j"], ["b", "k"]),
        inverse=True),
    # Three held batch digits.
    "dft_batch_held_8": dft_case(8,
        tensor([[2, 2], [2], [8]], [(0, 0), (0, 1), (1, 0)]),
        roles=(["b", "c", "j"], ["b", "c", "k"])),
    "dft_transformed_major_8": dft_case(8,
        tensor([[8], [2, 2, 2]], [(1, 0), (1, 1), (1, 2)]),
        roles=(["j", "b"], ["k", "b"])),
    "dft_inverse_2d_8": dft_case(8,
        tensor([[2, 2], [2, 2], [2, 4]], [(0, 0), (0, 1), None]),
        tensor([[2, 2], [2, 2], [4, 2]], [(0, 0), (0, 1), None],
               local=[[(2, 1)], [(1, 0), (1, 1)], [(2, 0)]]),
        roles=(["b", "j", "l"], ["b", "k", "m"]), inverse=True),

    # The first dimension's index held.
    "twiddle_a_held_4": twiddle_case(4,
        dims=[[2, 2], [4]], layout=[(0, 0), None]),
    # The second dimension's index held.
    "twiddle_b_held_4": twiddle_case(4,
        dims=[[4], [2, 2]], layout=[(1, 0), None]),
    # Both held.
    "twiddle_both_held_4": twiddle_case(4,
        dims=[[2, 2], [2, 4]], layout=[(0, 0), (1, 0)]),
    # The held digit of dimension a is minor, with its local digit major.
    "twiddle_a_held_minor_4": twiddle_case(4,
        dims=[[4, 2], [2, 4]], layout=[(0, 1), (1, 0)]),
    # A local dimension mixes digits of a and b, out of order.
    "twiddle_local_mixed_4": twiddle_case(4,
        dims=[[2, 2, 2], [2, 2]], layout=[(0, 1), (1, 0)],
        local=[[(1, 1), (0, 2)], [(0, 0)]]),
    "twiddle_replicated_4": twiddle_case(4,
        dims=[[2, 4], [8]], layout=[(0, 0), None]),
    "twiddle_inverse_4": twiddle_case(4, inverse=True,
        dims=[[2, 2], [2, 4]], layout=[(0, 0), (1, 0)]),
    "twiddle_held_pair_8": twiddle_case(8,
        dims=[[2, 2, 4], [2, 4]], layout=[(0, 0), (0, 1), (1, 0)]),
    "twiddle_inverse_mixed_8": twiddle_case(8, inverse=True,
        dims=[[2, 2, 2], [2, 2, 2]], layout=[(0, 1), (1, 2), (1, 0)],
        local=[[(1, 1), (0, 2)], [(0, 0)]]),

    # Both digits move from dimension 0 to dimension 1: all-to-alls.
    "relayout_all_to_all_4": relayout_case(4,
        tensor([[2, 2], [8]], [(0, 0), (0, 1)]),
        tensor([[4], [2, 2, 2]], [(1, 0), (1, 1)])),
    # One digit is dropped: an all-gather.
    "relayout_all_gather_4": relayout_case(4,
        tensor([[2, 2], [8]], [(0, 0), (0, 1)]),
        tensor([[2, 2], [8]], [(0, 0), None])),
    # One digit is taken on: a local slice.
    "relayout_local_slice_4": relayout_case(4,
        tensor([[2, 2], [8]], [(0, 0), None]),
        tensor([[2, 2], [8]], [(0, 0), (0, 1)])),
    # The two mesh digits trade places on the tensor.
    "relayout_swap_mesh_digits_4": relayout_case(4,
        tensor([[2, 2], [8]], [(0, 0), (0, 1)]),
        tensor([[2, 2], [8]], [(0, 1), (0, 0)])),
    # A local dimension of 4 becomes two mesh digits of 2.
    "relayout_local_to_mesh_4": relayout_case(4,
        tensor([[4], [8]], [None, None]),
        tensor([[2, 2], [8]], [(0, 0), (0, 1)])),
    # The output's local digits are merged into one dimension, minor digit first.
    "relayout_local_order_4": relayout_case(4,
        tensor([[2, 2], [2, 4]], [(0, 0), (1, 0)]),
        tensor([[2, 2], [2, 4]], [(0, 0), (1, 0)],
               local=[[(1, 1), (0, 1)]])),
    # A local dimension of 6 is cut as 2*3 on the input and 3*2 on the output,
    # with a mesh digit held on dimension 0.
    "relayout_unaligned_local_4": relayout_case(4,
        tensor([[2], [2, 3]], [(0, 0), None]),
        tensor([[2], [3, 2]], [(0, 0), None])),
    # The same cuts, where a mesh digit of 2 takes the major 2 on the input and
    # the minor 2 on the output.
    "relayout_unaligned_with_mesh_4": relayout_case(4,
        tensor([[2], [2, 3]], [(0, 0), (1, 0)]),
        tensor([[2], [3, 2]], [(0, 0), (1, 1)])),
    # Three digits move from dimension 0 to dimension 1.
    "relayout_all_to_all_8": relayout_case(8,
        tensor([[2, 2, 2], [8]], [(0, 0), (0, 1), (0, 2)]),
        tensor([[8], [2, 2, 2]], [(1, 0), (1, 1), (1, 2)])),
    # Two of three digits are dropped.
    "relayout_all_gather_8": relayout_case(8,
        tensor([[2, 2, 2], [8]], [(0, 0), (0, 1), (0, 2)]),
        tensor([[2, 2, 2], [8]], [(0, 0), None, None])),
    # The digits of the 4-way axis trade places.
    "relayout_swap_mesh_digits_8": relayout_case(8,
        tensor([[2, 2, 2], [8]], [(0, 0), (0, 1), (0, 2)]),
        tensor([[2, 2, 2], [8]], [(0, 0), (0, 2), (0, 1)])),
    # Unaligned cuts of a local dimension, with two mesh digits held and one
    # replicated.
    "relayout_unaligned_with_mesh_8": relayout_case(8,
        tensor([[2], [2, 3]], [(0, 0), (1, 0), None]),
        tensor([[2], [3, 2]], [(0, 0), (1, 1), None])),

    # The swapped digit is held by the middle mesh digit, so each device
    # gathers its partner half from the device two partition ids away. The
    # flip digit is local and the batch is held by the other two mesh digits.
    "srt_swap_held_flip_8": swap_case(8, flips=1,
        dims=[[2], [2], [2, 2, 2]], layout=[(2, 0), (0, 0), (2, 1)]),

    # The top digit is held by the middle mesh digit and the tensor replicated
    # over the other two: two blocks of 32 that swap each other's halo slabs
    # (two steps of radius 1 need 2 elements on each side).
    "stencil_held_top_8": stencil_case(8,
        tensor([[2, 32]], [None, (0, 0), None]), radius=1, steps=2),
}  # fmt: skip


class GrammarTermNumericsTest(parameterized.TestCase):
    def run_case(self, name, options=""):
        case = CASES[name]
        export = lower_term(
            term_module(case, case["kind"]),
            case["mesh"],
            f"expose-replicas {case.get('lower_options', '')} {options}",
        )
        rng = np.random.default_rng(0)
        xs = []
        for spec in case_inputs(case):
            shape = global_shape(spec)
            x = rng.standard_normal(shape)
            if case["dtype"] == np.complex64:
                x = x + 1j * rng.standard_normal(shape)
            xs.append(x.astype(case["dtype"]))
        # numpy computes in the wider type; the export in the case's.
        wide = np.complex128 if case["dtype"] == np.complex64 else np.float64
        expected = case["reference"](case, *(x.astype(wide) for x in xs))
        replicas = replica_count(case)
        if replicas > 1:
            expected = np.broadcast_to(expected, (replicas,) + expected.shape)
        return run_exported(export, xs, num_devices=case["devices"]), expected

    @parameterized.named_parameters(*[(name, name) for name in CASES])
    def test_matches_global_operator(self, name):
        actual, expected = self.run_case(name)
        tolerance = CASES[name]["tolerance"]
        assert_all_close(actual, [expected], tolerance, tolerance)

    @parameterized.named_parameters(*[(name, name) for name in CASES])
    def test_broken_lowering_is_caught(self, name):
        actual, expected = self.run_case(name, "mutate=lowering")
        tolerance = CASES[name]["tolerance"]
        with self.assertRaisesRegex(AssertionError, "max abs error"):
            assert_all_close(actual, [expected], tolerance, tolerance)

    @parameterized.named_parameters(
        *[(name, name) for name, case in CASES.items() if "parts_kind" in case]
    )
    def test_parts_match_lowering(self, name):
        case = CASES[name]
        lower_term(term_module(case, case["parts_kind"]), case["mesh"], "check-parts")


if __name__ == "__main__":
    from test_utils import fix_paths

    fix_paths()
    absltest.main()
