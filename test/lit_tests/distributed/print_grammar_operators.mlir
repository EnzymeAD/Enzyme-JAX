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

// A sliced dimension keeps Shardy's factor on the operand, whose size it
// matches, and gets an appended local axis on the result.
// CHECK: remark: grammar sdy.stablehlo.slice axes #distributed.operator_axes<([i, j])->([i, k]) {i=4, j=8, k=4}> signature [parallel, local, local]
func.func @slice(%a: tensor<4x8xf32>) -> tensor<4x4xf32> {
  %0 = stablehlo.slice %a [0:4, 2:6] : (tensor<4x8xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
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

// A padded 2-D convolution whose output is as wide as its input: the output's
// factors (j, k) take up each input window dimension whole, so Shardy drops
// the window factors and gives each kernel window dimension a size-1 factor of
// its own. Each such factor (m, n) is resized to the window and is local.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, l, k, j], [m, n, l, o])->([j, k, p, i]) {i=8, j=32, k=32, l=1, m=3, n=3, o=1, p=1}> signature [parallel, local, local, reduce(add), local, local, parallel, parallel]
// CANON: remark: grammar sdy.stablehlo.convolution
// CANON-NEXT: canonical: axes #distributed.operator_axes<([i, j, k, l], [m, n, j, o])->([l, k, p, i]) {i=8, j=1, k=32, l=32, m=3, n=3, o=1, p=1}> signature [parallel, reduce(add), local, local, local, local, parallel, parallel]
func.func @convolution_window_factors_dropped(%a: tensor<8x1x32x32xf64>, %k: tensor<3x3x1x1xf64>) -> tensor<32x32x1x8xf64> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, f, 1, 0]x[0, 1, i, o]->[0, 1, f, b], window = {pad = [[1, 1], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<8x1x32x32xf64>, tensor<3x3x1x1xf64>) -> tensor<32x32x1x8xf64>
  return %0 : tensor<32x32x1x8xf64>
}

// -----

// A 1-D "same"-padded convolution in the default dimension order likewise
// gets its kernel window factor (l) resized and local.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, j, k], [l, k, m])->([i, j, n]) {i=1, j=8, k=1, l=3, m=1, n=1}> signature [parallel, local, reduce(add), local, parallel, parallel]
func.func @convolution_same_padding(%a: tensor<1x8x1xf32>, %k: tensor<3x1x1xf32>) -> tensor<1x8x1xf32> {
  %0 = stablehlo.convolution(%a, %k) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {pad = [[1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x8x1xf32>, tensor<3x1x1xf32>) -> tensor<1x8x1xf32>
  return %0 : tensor<1x8x1xf32>
}

// -----

// Without padding, the input's window dimension (5) is wider than its
// factor j, which the output shares, so it gets an appended local axis (o);
// the kernel's own factor l is resized as above.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, o, k], [l, k, m])->([i, j, n]) {i=1, j=3, k=1, l=3, m=1, n=1, o=5}> signature [parallel, local, reduce(add), local, parallel, parallel, local]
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
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, o, k], [j, k, l])->([i, m, n]) {i=1, j=4, k=1, l=1, m=3, n=1, o=6}> signature [parallel, local, reduce(add), parallel, local, parallel, local]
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

// negative_convolution_unit_window: a size-1 kernel window dimension already
// matches its size-1 factor (m), which keeps its place and signature.
// CHECK: remark: grammar sdy.stablehlo.convolution axes #distributed.operator_axes<([i, j, k], [m, k, l])->([i, j, l]) {i=1, j=8, k=4, l=2, m=1}> signature [parallel, local, reduce(add), parallel, parallel]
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
