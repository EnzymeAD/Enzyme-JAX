// RUN: enzymexlamlir-opt --split-input-file --distributed-print-structure=tables %s 2>&1 >/dev/null | FileCheck %s

// With `tables`, distributed-print-structure also reports each key's event
// table: the fewest events a mesh digit needs to hold the sub-digit of a row
// (an input sub-digit, written <axis>:<extent>@<stride>, or none) at the input
// and the sub-digit of a column (an output sub-digit, or none) at the output,
// the least over every way to derive the key. `x` is impossible.

// An 8-point dft. Its most major sub-digit on each side is impossible to hold:
// every derivation's first dft leaf transforms the input's and its last
// dft leaf the output's, and a leaf is local on all of its axes. Holding the
// output's minor sub-digit costs one event from any other input sub-digit
// (a relayout moves the digit), and holding none at both ends is free.
// CHECK: table of dft roles {{.*}}{i=8, j=8}
// CHECK-NEXT: columns [1:2@4 1:2@2 1:2@1 none]
// CHECK-NEXT: row 0:2@4: x x x x
// CHECK-NEXT: row 0:2@2: x 2 1 1
// CHECK-NEXT: row 0:2@1: x 1 1 1
// CHECK-NEXT: row none: x 1 1 0
func.func @dft_8(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// A 12-point dft has four applications, of which only three are selected
// (the structure's); the table is over all of them. The sub-digit 3@2 is on an
// axis only in the unselected application with block 6, so its row (impossible
// everywhere if the table took the minimum over the selected applications
// only) shows that the table covers every application. The sub-digits are in a
// mixed radix, so rows are translated between 2@6-first and 3@4-first
// factorings of the same axis, and none to none is free.
// CHECK: table of dft roles {{.*}}{i=12, j=12}
// CHECK-NEXT: columns [1:2@6 1:3@4 1:2@3 1:2@2 1:3@2 1:2@1 1:3@1 none]
// CHECK: row 0:2@3: x x x 2 2 1 x 1
// CHECK: row 0:3@2: x x 2 x x x 2 1
// CHECK: row none: x x 1 1 1 1 1 0
func.func @dft_12(%a: tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [12] : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
  return %0 : tensor<12xcomplex<f32>>
}

// -----

// A two-dimensional dft has one table over the sub-digits of both dimensions,
// and treats the two dimensions alike: the rows of dimension 1 mirror those of
// dimension 0 across the columns.
// CHECK: table of dft roles {{.*}}{i=4, j=4, k=4, l=4}
// CHECK-NEXT: columns [2:2@2 2:2@1 3:2@2 3:2@1 none]
// CHECK-NEXT: row 0:2@2: 2 2 1 1 1
// CHECK-NEXT: row 0:2@1: 2 1 1 1 1
// CHECK-NEXT: row 1:2@2: 1 1 2 2 1
// CHECK-NEXT: row 1:2@1: 1 1 2 1 1
// CHECK-NEXT: row none: 1 1 1 1 0
func.func @dft_4x4(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}

// -----

// A twiddle's axes are parallel and on both sides: a mesh digit keeps the
// sub-digit it holds for free, and nothing else is possible.
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
func.func @twiddle_term() -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 8 : !a8
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<8><8, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f8)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f8) : !distributed.tensor<complex<f32>>
  // CHECK: table of twiddle roles {{.*}}{i=8, j=8}
  // CHECK-NEXT: columns [0:2@4 0:2@2 0:2@1 1:2@4 1:2@2 1:2@1 none]
  // CHECK-NEXT: row 0:2@4: 0 x x x x x x
  // CHECK-NEXT: row 0:2@2: x 0 x x x x x
  // CHECK-NEXT: row 0:2@1: x x 0 x x x x
  // CHECK-NEXT: row 1:2@4: x x x 0 x x x
  // CHECK-NEXT: row 1:2@2: x x x x 0 x x
  // CHECK-NEXT: row 1:2@1: x x x x x 0 x
  // CHECK-NEXT: row none: x x x x x x 0
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=8, j=8}> : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A relayout's custom-terminal axes pair the input's digits with the
// output's, digit for digit: the paired sub-digit is held for free, any other
// pair costs one event, including to and from none.
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
func.func @relayout_term() -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %c = distributed.LogicalMeshAxes 8 : !a8
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %cf = axis.factor %c : !distributed.logical_mesh_axis<8><8, 1>
  %ai = axis.product(%af : !f8)
  %ci = axis.product(%cf : !f8)
  %u = distributed.Tensor axes(%af : !f8) : !distributed.tensor<complex<f32>>
  // CHECK: table of relayout roles {{.*}}{i=8, j=8}
  // CHECK-NEXT: columns [1:2@4 1:2@2 1:2@1 none]
  // CHECK-NEXT: row 0:2@4: 0 1 1 1
  // CHECK-NEXT: row 0:2@2: 1 0 1 1
  // CHECK-NEXT: row 0:2@1: 1 1 0 1
  // CHECK-NEXT: row none: 1 1 1 0
  %r = distributed.GrammarTerm "relayout"(%u) axes(%ai : !axis.factor_group<8>, %ci : !axis.factor_group<8>) roles <([i])->([j]) {i=8, j=8}> : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %z = distributed.Tensor of %r axes(%cf : !f8) : !distributed.tensor<complex<f32>>
  return %z : !distributed.tensor<complex<f32>>
}

// -----

// A kind that isn't a registered grammar kind has no table.
// CHECK-NOT: table of
func.func @negative_no_rules(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
