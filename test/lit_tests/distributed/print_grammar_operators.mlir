// RUN: enzymexlamlir-opt --split-input-file --distributed-print-grammar-operators %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-grammar-operators=canonical %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CANON

// distributed-print-grammar-operators reports each op's grammar description
// as a remark (remarks go to stderr): its kind, operator axes, and one base
// signature entry per operator axis. Ops described through their Shardy rule
// have kind `sdy.<op name>`, with the rule's factors as operator axes. With
// `canonical`, the remark also gives the axes renumbered by first appearance.

// A contraction axis reduces with add. Canonicalized, the contraction axis is
// numbered second, still shared by both operands, and the signature follows it.
// CHECK: remark: grammar sdy.stablehlo.dot_general axes #distributed.operator_axes<([i, k], [k, j])->([i, j]) {i=4, j=16, k=8}> signature [parallel, parallel, reduce(add)]
// CANON: remark: grammar sdy.stablehlo.dot_general
// CANON-NEXT: canonical: axes #distributed.operator_axes<([i, j], [j, k])->([i, k]) {i=4, j=8, k=16}> signature [parallel, reduce(add), parallel]
func.func @dot_general(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// Elementwise axes are carried through. They are already canonical.
// CHECK: remark: grammar sdy.stablehlo.add axes #distributed.operator_axes<([i, j], [i, j])->([i, j]) {i=4, j=8}> signature [parallel, parallel]
// CANON: remark: grammar sdy.stablehlo.add
// CANON-NEXT: canonical: axes #distributed.operator_axes<([i, j], [i, j])->([i, j]) {i=4, j=8}> signature [parallel, parallel]
func.func @elementwise(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// A reduce's reduction axis carries its body's reduce kind.
// CHECK: remark: grammar sdy.stablehlo.reduce axes #distributed.operator_axes<([i, j], [])->([i]) {i=4, j=8}> signature [parallel, reduce(max)]
func.func @reduce_max(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %init = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %0 = stablehlo.reduce(%a init: %init) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A reshape merges two operand dimensions into one result dimension.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([i, j])->([ij]) {i=4, j=8}> signature [parallel, parallel]
func.func @reshape(%a: tensor<4x8xf32>) -> tensor<32xf32> {
  %0 = stablehlo.reshape %a : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// -----

// A reshape whose shapes share a leading 2 and a trailing 3, with the middle
// regrouped (5*2 against 2*5). The shared digits are parallel axes on both
// tensors; each regrouped digit is a local axis of its own tensor.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([ij, kn])->([il, mn]) {i=2, j=5, k=2, l=2, m=5, n=3}> signature [parallel, local, local, local, local, parallel]
// CANON: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([ij, kn])->([il, mn])
// CANON-NEXT: canonical: axes #distributed.operator_axes<([ij, kl])->([im, nl]) {i=2, j=5, k=2, l=3, m=2, n=5}> signature [parallel, local, local, parallel, local, local]
func.func @reshape_coprime(%a: tensor<10x6xf32>) -> tensor<4x15xf32> {
  %0 = stablehlo.reshape %a : (tensor<10x6xf32>) -> tensor<4x15xf32>
  return %0 : tensor<4x15xf32>
}

// -----

// Size-1 dimensions are local axes of their own; the 8 is parallel.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<({{\[}}[[UNIT:[a-z]]], [[EIGHT:[a-z]]], [[OTHER_UNIT:[a-z]]]])->({{\[}}[[EIGHT]]])
// CHECK-SAME: signature [parallel, local, local]
func.func @reshape_unit_dimensions(%a: tensor<1x8x1xf32>) -> tensor<8xf32> {
  %0 = stablehlo.reshape %a : (tensor<1x8x1xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Two regrouped stretches with a shared digit between them.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([ij, k, no, p])->([il, m, nq, r]) {i=2, j=3, k=5, l=5, m=3, n=2, o=3, p=5, q=5, r=3}> signature [parallel, local, local, local, local, parallel, local, local, local, local]
func.func @reshape_coprime_twice(%a: tensor<6x5x6x5xf32>) -> tensor<10x3x10x3xf32> {
  %0 = stablehlo.reshape %a : (tensor<6x5x6x5xf32>) -> tensor<10x3x10x3xf32>
  return %0 : tensor<10x3x10x3xf32>
}

// -----

// A regrouped stretch ends where both shapes can be cut, so the digit they
// share after it (the trailing 2 of 3x8 against 2x2x6) is parallel.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([i, jn])->([k, l, mn]) {i=3, j=4, k=2, l=2, m=3, n=2}> signature [local, local, local, local, local, parallel]
func.func @reshape_regrouped_then_shared(%a: tensor<3x8xf32>) -> tensor<2x2x6xf32> {
  %0 = stablehlo.reshape %a : (tensor<3x8xf32>) -> tensor<2x2x6xf32>
  return %0 : tensor<2x2x6xf32>
}

// -----

// No shared digit: every axis is local.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([i, j])->([k, l]) {i=2, j=3, k=3, l=2}> signature [local, local, local, local]
func.func @negative_reshape_no_shared_digit(%a: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %0 = stablehlo.reshape %a : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %0 : tensor<3x2xf32>
}

// -----

// A rule on the op that isn't custom is Shardy's registry output, and the
// reshape's own rule replaces it.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([ij, kn])->([il, mn]) {i=2, j=5, k=2, l=2, m=5, n=3}> signature [parallel, local, local, local, local, parallel]
func.func @reshape_registry_rule_on_op(%a: tensor<10x6xf32>) -> tensor<4x15xf32> {
  %0 = stablehlo.reshape %a {sdy.sharding_rule = #sdy.op_sharding_rule<([ij, lm])->([ij, km]) {i=2, j=5, k=5, l=2, m=3} need_replication={k, l} permutation={j}>} : (tensor<10x6xf32>) -> tensor<4x15xf32>
  return %0 : tensor<4x15xf32>
}

// -----

// A custom rule on the op is the frontend's, and is kept.
// CHECK: remark: grammar sdy.stablehlo.reshape axes #distributed.operator_axes<([i, j])->([k, l]) {i=10, j=6, k=4, l=15}> signature [parallel, parallel, parallel, parallel]
func.func @reshape_custom_rule_on_op(%a: tensor<10x6xf32>) -> tensor<4x15xf32> {
  %0 = stablehlo.reshape %a {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, l]) {i=10, j=6, k=4, l=15}, custom>} : (tensor<10x6xf32>) -> tensor<4x15xf32>
  return %0 : tensor<4x15xf32>
}

// -----

// A transpose permutes which dimension each axis is on. Canonicalized, the
// operand's axes come first and the permutation moves to the result.
// CHECK: remark: grammar sdy.stablehlo.transpose axes #distributed.operator_axes<([j, i])->([i, j]) {i=8, j=4}> signature [parallel, parallel]
// CANON: remark: grammar sdy.stablehlo.transpose
// CANON-NEXT: canonical: axes #distributed.operator_axes<([i, j])->([j, i]) {i=4, j=8}> signature [parallel, parallel]
func.func @transpose(%a: tensor<4x8xf32>) -> tensor<8x4xf32> {
  %0 = stablehlo.transpose %a, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A sliced dimension wider than half keeps Shardy's factor on the operand,
// whose size it matches, and gets an appended local axis on the result.
// CHECK: remark: grammar sdy.stablehlo.slice axes #distributed.operator_axes<([i, j])->([i, k]) {i=4, j=8, k=6}> signature [parallel, local, local]
func.func @slice(%a: tensor<4x8xf32>) -> tensor<4x6xf32> {
  %0 = stablehlo.slice %a [0:4, 1:7] : (tensor<4x8xf32>) -> tensor<4x6xf32>
  return %0 : tensor<4x6xf32>
}

// -----

// A padded dimension likewise gets an appended local axis on the result.
// CHECK: remark: grammar sdy.stablehlo.pad axes #distributed.operator_axes<([i], [])->([j]) {i=8, j=12}> signature [local, local]
func.func @pad(%a: tensor<8xf32>, %value: tensor<f32>) -> tensor<12xf32> {
  %0 = stablehlo.pad %a, %value, low = [1], high = [3], interior = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<12xf32>
  return %0 : tensor<12xf32>
}

// -----

// A pad that keeps a dimension's size but shifts it is local there: each
// device's block needs elements of its neighbour's. The untouched dimension
// stays parallel.
// CHECK: remark: grammar sdy.stablehlo.pad axes #distributed.operator_axes<([i, j], [])->([i, j]) {i=8, j=4}> signature [local, parallel]
func.func @pad_shift_same_size(%a: tensor<8x4xf32>, %value: tensor<f32>) -> tensor<8x4xf32> {
  %0 = stablehlo.pad %a, %value, low = [-1, 0], high = [1, 0], interior = [0, 0] : (tensor<8x4xf32>, tensor<f32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// Interior padding with a cropping edge also keeps the size and moves data.
// CHECK: remark: grammar sdy.stablehlo.pad axes #distributed.operator_axes<([i, j], [])->([i, j]) {i=8, j=4}> signature [local, parallel]
func.func @pad_interior_same_size(%a: tensor<8x4xf32>, %value: tensor<f32>) -> tensor<8x4xf32> {
  %0 = stablehlo.pad %a, %value, low = [0, 0], high = [-7, 0], interior = [1, 0] : (tensor<8x4xf32>, tensor<f32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// negative_pad_zero: a pad with no padding moves nothing and stays parallel.
// CHECK: remark: grammar sdy.stablehlo.pad axes #distributed.operator_axes<([i, j], [])->([i, j]) {i=8, j=4}> signature [parallel, parallel]
func.func @negative_pad_zero(%a: tensor<8x4xf32>, %value: tensor<f32>) -> tensor<8x4xf32> {
  %0 = stablehlo.pad %a, %value, low = [0, 0], high = [0, 0], interior = [0, 0] : (tensor<8x4xf32>, tensor<f32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A dynamic_update_slice is local along a dimension where the update is
// smaller than the operand: the operand/result axis and the update's own axis.
// The full-size dimension stays parallel.
// CHECK: remark: grammar sdy.stablehlo.dynamic_update_slice axes #distributed.operator_axes<([i, k], [j, k], [], [])->([i, k]) {i=8, j=2, k=4}> signature [local, local, parallel]
func.func @dynamic_update_slice_partial(%a: tensor<8x4xf32>, %update: tensor<2x4xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<8x4xf32> {
  %0 = stablehlo.dynamic_update_slice %a, %update, %i, %j : (tensor<8x4xf32>, tensor<2x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// With constant start indices, Shardy leaves the update's own axis
// pass-through; it is local all the same.
// CHECK: remark: grammar sdy.stablehlo.dynamic_update_slice axes #distributed.operator_axes<([i, k], [j, k], [], [])->([i, k]) {i=8, j=2, k=4}> signature [local, local, parallel]
func.func @dynamic_update_slice_constant_indices(%a: tensor<8x4xf32>, %update: tensor<2x4xf32>) -> tensor<8x4xf32> {
  %i = stablehlo.constant dense<5> : tensor<i32>
  %j = stablehlo.constant dense<0> : tensor<i32>
  %0 = stablehlo.dynamic_update_slice %a, %update, %i, %j : (tensor<8x4xf32>, tensor<2x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// negative_dynamic_update_slice_full: a full-size update overwrites each
// block in place and stays parallel.
// CHECK: remark: grammar sdy.stablehlo.dynamic_update_slice axes #distributed.operator_axes<([i, j], [i, j], [], [])->([i, j]) {i=8, j=4}> signature [parallel, parallel]
func.func @negative_dynamic_update_slice_full(%a: tensor<8x4xf32>, %update: tensor<8x4xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<8x4xf32> {
  %0 = stablehlo.dynamic_update_slice %a, %update, %i, %j : (tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A padded 2-D convolution whose output is as wide as its input: the input
// and output share the spatial factors (j, l), and each kernel window
// dimension has a factor of its own (k, m), which is local.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, n, l, j], [k, m, n, o])->([j, l, p, i]) {i=8, j=32, k=3, l=32, m=3, n=1, o=1, p=1}> signature [parallel, local, local, local, local, reduce(add), parallel, parallel]
// CANON: remark: grammar sdy.stablehlo.convolution
// CANON-NEXT: canonical: axes #distributed.operator_axes<([i, j, k, l], [m, n, j, o])->([l, k, p, i]) {i=8, j=1, k=32, l=32, m=3, n=3, o=1, p=1}> signature [parallel, reduce(add), local, local, local, local, parallel, parallel]
func.func @convolution_kernel_window_factors(%a: tensor<8x1x32x32xf64>, %k: tensor<3x3x1x1xf64>) -> tensor<32x32x1x8xf64> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, f, 1, 0]x[0, 1, i, o]->[0, 1, f, b], window = {pad = [[1, 1], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<8x1x32x32xf64>, tensor<3x3x1x1xf64>) -> tensor<32x32x1x8xf64>
  return %0 : tensor<32x32x1x8xf64>
}

// -----

// A 1-D "same"-padded convolution in the default dimension order likewise
// gives its kernel window a local factor of its own (k).
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, j, l], [k, l, m])->([i, j, n]) {i=1, j=8, k=3, l=1, m=1, n=1}> signature [parallel, local, local, reduce(add), parallel, parallel]
func.func @convolution_same_padding(%a: tensor<1x8x1xf32>, %k: tensor<3x1x1xf32>) -> tensor<1x8x1xf32> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {pad = [[1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x8x1xf32>, tensor<3x1x1xf32>) -> tensor<1x8x1xf32>
  return %0 : tensor<1x8x1xf32>
}

// -----

// Without padding, the input's window dimension (5) is wider than its
// factor j, which the output shares, so it gets an appended local axis (o);
// the kernel window has its own local factor k as above.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, o, l], [k, l, m])->([i, j, n]) {i=1, j=3, k=3, l=1, m=1, n=1, o=5}> signature [parallel, local, local, reduce(add), parallel, parallel, local]
func.func @convolution_valid_padding(%a: tensor<1x5x1xf32>, %k: tensor<3x1x1xf32>) -> tensor<1x3x1xf32> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x5x1xf32>, tensor<3x1x1xf32>) -> tensor<1x3x1xf32>
  return %0 : tensor<1x3x1xf32>
}

// -----

// A strided convolution: Shardy clamps the window factor (k) to what the
// window count (j) leaves of the input, 10 / 4 = 2, so it fits neither the
// input (4 * 2 != 10) nor the kernel (2 != 3). The input dimension gets an
// appended local axis (o) and k, mapped by no dimension it fits, is resized to
// the kernel's window and local.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, o, l], [k, l, m])->([i, j, n]) {i=1, j=4, k=3, l=1, m=1, n=1, o=10}> signature [parallel, local, local, reduce(add), parallel, parallel, local]
func.func @convolution_clamped_window(%a: tensor<1x10x1xf32>, %k: tensor<3x1x1xf32>) -> tensor<1x4x1xf32> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x10x1xf32>, tensor<3x1x1xf32>) -> tensor<1x4x1xf32>
  return %0 : tensor<1x4x1xf32>
}

// -----

// The same clamping in both window dimensions of a 2-D strided convolution:
// k and m are resized to 3, and the input's window dimensions get appended
// axes p and q.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, p, q, n], [k, m, n, o])->([i, j, l, o]) {i=1, j=3, k=3, l=3, m=3, n=4, o=8, p=7, q=7}> signature [parallel, local, local, local, local, reduce(add), parallel, local, local]
func.func @convolution_clamped_window_2d(%a: tensor<1x7x7x4xf32>, %k: tensor<3x3x4x8xf32>) -> tensor<1x3x3x8xf32> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [2, 2]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x7x7x4xf32>, tensor<3x3x4x8xf32>) -> tensor<1x3x3x8xf32>
  return %0 : tensor<1x3x3x8xf32>
}

// -----

// A window wider than the window count: the window factor (j) fits the
// kernel but not the input, which gets an appended axis (o). j still maps the
// kernel and is local, because sharding it would split the kernel while the
// input stays whole.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, o, l], [j, l, m])->([i, k, n]) {i=1, j=4, k=3, l=1, m=1, n=1, o=6}> signature [parallel, local, local, reduce(add), parallel, parallel, local]
func.func @convolution_window_wider_than_count(%a: tensor<1x6x1xf32>, %k: tensor<4x1x1xf32>) -> tensor<1x3x1xf32> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x6x1xf32>, tensor<4x1x1xf32>) -> tensor<1x3x1xf32>
  return %0 : tensor<1x3x1xf32>
}

// -----

// A custom rule whose only use of a reduction factor (j) is sized wrong: j is
// resized to the dimension and local.
// CHECK: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j])->([i]) {i=8, j=4}> signature [parallel, local]
func.func @custom_rule_single_use_resized(%a: tensor<8x4xf32>) -> tensor<8xf32> {
  %0 = stablehlo.custom_call @foo(%a) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i]) {i=8, j=2} reduction={j}, custom>} : (tensor<8x4xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A size-1 kernel window dimension already matches its size-1 factor (m),
// which is not resized. The spatial factor (j) is parallel, since each output
// position reads only its own input position.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, j, k], [m, k, l])->([i, j, l]) {i=1, j=8, k=4, l=2, m=1}> signature [parallel, parallel, reduce(add), parallel, parallel]
func.func @negative_convolution_unit_window(%a: tensor<1x8x4xf32>, %k: tensor<1x4x2xf32>) -> tensor<1x8x2xf32> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x8x4xf32>, tensor<1x4x2xf32>) -> tensor<1x8x2xf32>
  return %0 : tensor<1x8x2xf32>
}

// -----

// A complex FFT is a dft: the transformed dimension's input and output axes
// are local, and the batch axis is carried through.
// CHECK: remark: grammar dft axes #distributed.operator_axes<([i, j])->([i, k]) {i=2, j=16, k=16}> signature [parallel, local, local]
// CHECK-NOT: params
func.func @fft(%x: tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [16] : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
  return %0 : tensor<2x16xcomplex<f32>>
}

// -----

// A 2-D FFT is a 2-D dft: each transformed dimension pairs an input axis with
// an output axis, and the batch axis is carried through.
// CHECK: remark: grammar dft axes #distributed.operator_axes<([i, j, k])->([i, l, m]) {i=2, j=4, k=8, l=4, m=8}> signature [parallel, local, local, local, local]
func.func @fft_2d(%x: tensor<2x4x8xcomplex<f32>>) -> tensor<2x4x8xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [4, 8] : (tensor<2x4x8xcomplex<f32>>) -> tensor<2x4x8xcomplex<f32>>
  return %0 : tensor<2x4x8xcomplex<f32>>
}

// -----

// An IFFT is an inverse dft.
// CHECK: remark: grammar dft axes #distributed.operator_axes<([i])->([j]) {i=8, j=8}> signature [local, local] params {inverse = true}
func.func @ifft(%x: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = IFFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// An rng_bit_generator's output is local: each device would draw the same
// numbers from the one replicated state.
// CHECK: remark: grammar sdy.stablehlo.rng_bit_generator axes #distributed.operator_axes<([i])->([i], [j, k]) {i=2, j=8, k=4}> signature [local, local, local]
func.func @rng_bit_generator_output(%state: tensor<2xui64>) -> (tensor<2xui64>, tensor<8x4xui32>) {
  %0, %1 = stablehlo.rng_bit_generator %state, algorithm = DEFAULT : (tensor<2xui64>) -> (tensor<2xui64>, tensor<8x4xui32>)
  return %0, %1 : tensor<2xui64>, tensor<8x4xui32>
}

// -----

// An Eigh custom_call is local along its matrix dimensions and parallel along
// its batch dimension.
// CHECK: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k])->([i, j, k], [i, k]) {i=3, j=4, k=4}> signature [parallel, local, local]
func.func @eigh_matrix(%a: tensor<3x4x4xf32>) -> (tensor<3x4x4xf32>, tensor<3x4xf32>) {
  %0:2 = stablehlo.custom_call @Eigh(%a) : (tensor<3x4x4xf32>) -> (tensor<3x4x4xf32>, tensor<3x4xf32>)
  return %0#0, %0#1 : tensor<3x4x4xf32>, tensor<3x4xf32>
}

// -----

// A Cholesky custom_call is local along its matrix dimensions and parallel
// along its batch dimension.
// CHECK: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k])->([i, j, k]) {i=3, j=4, k=4}> signature [parallel, local, local]
func.func @cholesky_matrix(%a: tensor<3x4x4xf32>) -> tensor<3x4x4xf32> {
  %0 = stablehlo.custom_call @Cholesky(%a) : (tensor<3x4x4xf32>) -> tensor<3x4x4xf32>
  return %0 : tensor<3x4x4xf32>
}

// -----

// negative_custom_call_pointwise: another pointwise custom_call target stays
// parallel along every dimension.
// CHECK: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k])->([i, j, k]) {i=3, j=4, k=4}> signature [parallel, parallel, parallel]
func.func @negative_custom_call_pointwise(%a: tensor<3x4x4xf32>) -> tensor<3x4x4xf32> {
  %0 = stablehlo.custom_call @mhlo.erf(%a) : (tensor<3x4x4xf32>) -> tensor<3x4x4xf32>
  return %0 : tensor<3x4x4xf32>
}

// -----

// A batched LAPACK eigensolver, with the Shardy rule JAX attaches, is parallel
// along its batch dimension (num_batch_dims) and local along every matrix,
// eigenvalue and info dimension past it.
// CHECK: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k])->([i, l, m], [i, n], [i]) {i=4, j=8, k=8, l=8, m=8, n=8}> signature [parallel, local, local, local, local, local]
func.func @solver_batched_eigen(%a: tensor<4x8x8xf32>) -> (tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>) {
  %0:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%a) {mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, operand_layouts = [dense<[1, 2, 0]> : tensor<3xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<[1, 2, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>], sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=4, j=8, k=8, l=8, m=8, n=8}, custom>} : (tensor<4x8x8xf32>) -> (tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>
}

// -----

// negative_solver_unparsable_batch_count: a num_batch_dims that isn't a
// decimal count in range counts as no batch dimensions, so the eigensolver is
// local along every dimension.
// CHECK: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k])->([i, l, m], [i, n], [i]) {i=4, j=8, k=8, l=8, m=8, n=8}> signature [local, local, local, local, local, local]
func.func @negative_solver_unparsable_batch_count(%a: tensor<4x8x8xf32>) -> (tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>) {
  %0:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%a) {mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "one"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=4, j=8, k=8, l=8, m=8, n=8}, custom>} : (tensor<4x8x8xf32>) -> (tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>
}

// -----

// negative_solver_batch_count_out_of_range: a num_batch_dims past operand 0's
// batch rank counts as no batch dimensions too.
// CHECK: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k])->([i, l, m], [i, n], [i]) {i=4, j=8, k=8, l=8, m=8, n=8}> signature [local, local, local, local, local, local]
func.func @negative_solver_batch_count_out_of_range(%a: tensor<4x8x8xf32>) -> (tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>) {
  %0:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%a) {mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "2"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=4, j=8, k=8, l=8, m=8, n=8}, custom>} : (tensor<4x8x8xf32>) -> (tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>)
  return %0#0, %0#1, %0#2 : tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4xi32>
}

// -----

// A batched custom call of a routine the compute cost has no count for, here
// a singular value decomposition, is parallel along its batch dimension
// (num_batch_dims) and local along every dimension past it.
// CHECK-LABEL: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k])->([i, l, m], [i, n], [i, o, p], [i, q, r], [i]) {i=4, j=8, k=8, l=8, m=8, n=8, o=8, p=8, q=8, r=8}>
// CHECK-SAME: signature [parallel, local, local, local, local, local, local, local, local, local]
func.func @batched_call_unknown_routine(%a: tensor<4x8x8xf32>) -> (tensor<4x8xf32>, tensor<4x8x8xf32>) {
  %0:5 = stablehlo.custom_call @lapack_sgesdd_ffi(%a) {mhlo.backend_config = {mode = 65 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i, o, p], [i, q, r], [i]) {i=4, j=8, k=8, l=8, m=8, n=8, o=8, p=8, q=8, r=8}, custom>} : (tensor<4x8x8xf32>) -> (tensor<4x8x8xf32>, tensor<4x8xf32>, tensor<4x8x8xf32>, tensor<4x8x8xf32>, tensor<4xi32>)
  return %0#1, %0#2 : tensor<4x8xf32>, tensor<4x8x8xf32>
}

// -----

// A batched triangular solve, whose two operands are a matrix and a block of
// right-hand sides, is parallel along the batch they share and local along
// both matrices' dimensions.
// CHECK-LABEL: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j, k], [i, l, m])->([i, n, o]) {i=2, j=4, k=4, l=4, m=3, n=4, o=3}>
// CHECK-SAME: signature [parallel, local, local, local, local, local, local]
func.func @batched_call_triangular_solve(%a: tensor<2x4x4xf32>, %b: tensor<2x4x3xf32>) -> tensor<2x4x3xf32> {
  %0 = stablehlo.custom_call @lapack_strsm_ffi(%a, %b) {mhlo.backend_config = {diag = 78 : ui8, side = 76 : ui8, trans_x = 78 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k], [i, l, m])->([i, n, o]) {i=2, j=4, k=4, l=4, m=3, n=4, o=3}, custom>} : (tensor<2x4x4xf32>, tensor<2x4x3xf32>) -> tensor<2x4x3xf32>
  return %0 : tensor<2x4x3xf32>
}

// -----

// A batched tridiagonal solve, whose diagonals have one dimension past the
// batch and whose right-hand sides have two, is parallel along the batch
// alone.
// CHECK-LABEL: remark: grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j], [i, k], [i, l], [i, m, n])->([i, o], [i, p], [i, q], [i, r, s], [i]) {i=2, j=5, k=5, l=5, m=5, n=3, o=5, p=5, q=5, r=5, s=3}>
// CHECK-SAME: signature [parallel, local, local, local, local, local, local, local, local, local, local]
func.func @batched_call_tridiagonal_solve(%l: tensor<2x5xf32>, %d: tensor<2x5xf32>, %u: tensor<2x5xf32>, %b: tensor<2x5x3xf32>) -> tensor<2x5x3xf32> {
  %0:5 = stablehlo.custom_call @lapack_sgtsv_ffi(%l, %d, %u, %b) {mhlo.frontend_attributes = {num_batch_dims = "1"}, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k], [i, l], [i, m, n])->([i, o], [i, p], [i, q], [i, r, s], [i]) {i=2, j=5, k=5, l=5, m=5, n=3, o=5, p=5, q=5, r=5, s=3}, custom>} : (tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5x3xf32>) -> (tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5xf32>, tensor<2x5x3xf32>, tensor<2xi32>)
  return %0#3 : tensor<2x5x3xf32>
}

// -----

// A scatter's index batch axis (i, the edges) is custom-terminal, since the
// scatter's base case reduces over it itself, and its indexed table axis (k,
// the rows) is carried through.
// CHECK: remark: grammar sdy.stablehlo.scatter axes #distributed.operator_axes<([k, j], [i, l], [i, j])->([k, j]) {i=6, j=4, k=8, l=1}> signature [custom-terminal, parallel, parallel, local]
func.func @scatter_add(%table: tensor<8x4xf32>, %ids: tensor<6x1xi32>, %updates: tensor<6x4xf32>) -> tensor<8x4xf32> {
  %0 = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }) : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A scatter-max's edges are custom-terminal too: max has an identity.
// CHECK: remark: grammar sdy.stablehlo.scatter axes #distributed.operator_axes<([k, j], [i, l], [i, j])->([k, j]) {i=6, j=4, k=8, l=1}> signature [custom-terminal, parallel, parallel, local]
func.func @scatter_max(%table: tensor<8x4xf32>, %ids: tensor<6x1xi32>, %updates: tensor<6x4xf32>) -> tensor<8x4xf32> {
  %0 = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.maximum %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }) : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// An overwrite scatter's combiner is no reduction, so its edges stay local;
// its rows are carried through.
// CHECK: remark: grammar sdy.stablehlo.scatter axes #distributed.operator_axes<([k, j], [i, l], [i, j])->([k, j]) {i=6, j=4, k=8, l=1}> signature [local, parallel, parallel, local]
func.func @negative_scatter_overwrite(%table: tensor<8x4xf32>, %ids: tensor<6x1xi32>, %updates: tensor<6x4xf32>) -> tensor<8x4xf32> {
  %0 = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A variadic scatter-add's combiner is a reduction to Shardy, but not one
// with a single kind, so its edges stay local.
// CHECK: remark: grammar sdy.stablehlo.scatter axes #distributed.operator_axes<([k, j], [k, j], [i, l], [i, j], [i, j])->([k, j], [k, j]) {i=6, j=4, k=8, l=1}> signature [local, parallel, parallel, local]
func.func @negative_scatter_variadic_add(%table: tensor<8x4xf32>, %table2: tensor<8x4xf32>, %ids: tensor<6x1xi32>, %updates: tensor<6x4xf32>, %updates2: tensor<6x4xf32>) -> tensor<8x4xf32> {
  %0:2 = "stablehlo.scatter"(%table, %table2, %ids, %updates, %updates2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f32>, %a2: tensor<f32>, %b: tensor<f32>, %b2: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    %r2 = stablehlo.add %a2, %b2 : tensor<f32>
    stablehlo.return %r, %r2 : tensor<f32>, tensor<f32>
  }) : (tensor<8x4xf32>, tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>, tensor<6x4xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>)
  return %0#0 : tensor<8x4xf32>
}

// -----

// A complex scatter-max's combiner has a kind, but complex numbers have no
// order and so max no identity to fill the other devices' tables with: its
// edges stay local.
// CHECK: remark: grammar sdy.stablehlo.scatter axes #distributed.operator_axes<([k, j], [i, l], [i, j])->([k, j]) {i=6, j=4, k=8, l=1}> signature [local, parallel, parallel, local]
func.func @negative_scatter_complex_max(%table: tensor<8x4xcomplex<f32>>, %ids: tensor<6x1xi32>, %updates: tensor<6x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>> {
  %0 = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<complex<f32>>, %b: tensor<complex<f32>>):
    %r = stablehlo.maximum %a, %b : tensor<complex<f32>>
    stablehlo.return %r : tensor<complex<f32>>
  }) : (tensor<8x4xcomplex<f32>>, tensor<6x1xi32>, tensor<6x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
  return %0 : tensor<8x4xcomplex<f32>>
}

// -----

// f8E8M0FNU has no zero, so addition has no identity to fill the other
// devices' tables with: a scatter-add over it keeps its edges local.
// CHECK: remark: grammar sdy.stablehlo.scatter axes #distributed.operator_axes<([k, j], [i, l], [i, j])->([k, j]) {i=6, j=4, k=8, l=1}> signature [local, parallel, parallel, local]
func.func @negative_scatter_add_f8E8M0FNU(%table: tensor<8x4xf8E8M0FNU>, %ids: tensor<6x1xi32>, %updates: tensor<6x4xf8E8M0FNU>) -> tensor<8x4xf8E8M0FNU> {
  %0 = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f8E8M0FNU>, %b: tensor<f8E8M0FNU>):
    %r = stablehlo.add %a, %b : tensor<f8E8M0FNU>
    stablehlo.return %r : tensor<f8E8M0FNU>
  }) : (tensor<8x4xf8E8M0FNU>, tensor<6x1xi32>, tensor<6x4xf8E8M0FNU>) -> tensor<8x4xf8E8M0FNU>
  return %0 : tensor<8x4xf8E8M0FNU>
}

// -----

// f8E8M0FNU is unsigned, and its least value, 2^-127, is the identity of max:
// a scatter-max over it keeps its edges custom-terminal.
// CHECK: remark: grammar sdy.stablehlo.scatter axes #distributed.operator_axes<([k, j], [i, l], [i, j])->([k, j]) {i=6, j=4, k=8, l=1}> signature [custom-terminal, parallel, parallel, local]
func.func @scatter_max_f8E8M0FNU(%table: tensor<8x4xf8E8M0FNU>, %ids: tensor<6x1xi32>, %updates: tensor<6x4xf8E8M0FNU>) -> tensor<8x4xf8E8M0FNU> {
  %0 = "stablehlo.scatter"(%table, %ids, %updates) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f8E8M0FNU>, %b: tensor<f8E8M0FNU>):
    %r = stablehlo.maximum %a, %b : tensor<f8E8M0FNU>
    stablehlo.return %r : tensor<f8E8M0FNU>
  }) : (tensor<8x4xf8E8M0FNU>, tensor<6x1xi32>, tensor<6x4xf8E8M0FNU>) -> tensor<8x4xf8E8M0FNU>
  return %0 : tensor<8x4xf8E8M0FNU>
}

// -----

// A gather's indexed table axis (k, the rows) is custom-terminal: the
// gather's base case communicates over it itself.
// CHECK: remark: grammar sdy.stablehlo.gather axes #distributed.operator_axes<([k, j], [i, l])->([i, j]) {i=6, j=4, k=8, l=1}> signature [parallel, parallel, custom-terminal, local]
func.func @gather_rows(%table: tensor<8x4xf32>, %ids: tensor<6x1xi32>) -> tensor<6x4xf32> {
  %0 = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
  return %0 : tensor<6x4xf32>
}

// -----

// A gather over f8E8M0FNU, which has no zero for the non-owners to select,
// keeps its rows local.
// CHECK: remark: grammar sdy.stablehlo.gather axes #distributed.operator_axes<([k, j], [i, l])->([i, j]) {i=6, j=4, k=8, l=1}> signature [parallel, parallel, local, local]
func.func @negative_gather_rows_f8E8M0FNU(%table: tensor<8x4xf8E8M0FNU>, %ids: tensor<6x1xi32>) -> tensor<6x4xf8E8M0FNU> {
  %0 = "stablehlo.gather"(%table, %ids) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> : (tensor<8x4xf8E8M0FNU>, tensor<6x1xi32>) -> tensor<6x4xf8E8M0FNU>
  return %0 : tensor<6x4xf8E8M0FNU>
}
