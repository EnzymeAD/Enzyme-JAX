// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// The program-form distributed.Term names a registered kind and lists every
// dimension of its tensors in its roles, its batch after the kind's own
// dimensions. The kind's own checks apply to those roles.

// A kind that isn't registered.
func.func @negative_unregistered_kind(%x: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  // expected-error @+1 {{names an unregistered grammar kind 'no.such.kind'}}
  %y = distributed.Term "no.such.kind"(%x) roles <([i])->([j]) {i=8, j=8}> : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %y : tensor<8xcomplex<f32>>
}

// -----

// Two outputs against roles for one.
func.func @negative_missing_output_position(%x: tensor<8xcomplex<f32>>) -> (tensor<8xcomplex<f32>>, tensor<8xcomplex<f32>>) {
  // expected-error @+1 {{has 2 outputs but its roles list 1}}
  %y:2 = distributed.Term "dft"(%x) roles <([i])->([j]) {i=8, j=8}> : (tensor<8xcomplex<f32>>) -> (tensor<8xcomplex<f32>>, tensor<8xcomplex<f32>>)
  return %y#0, %y#1 : tensor<8xcomplex<f32>>, tensor<8xcomplex<f32>>
}

// -----

// A batch dimension left out of the roles.
func.func @negative_batch_not_in_roles(%x: tensor<8x2xcomplex<f32>>) -> tensor<8x2xcomplex<f32>> {
  // expected-error @+1 {{input 0 has rank 2 but its roles list 1 dimensions}}
  %y = distributed.Term "dft"(%x) roles <([i])->([j]) {i=8, j=8}> : (tensor<8x2xcomplex<f32>>) -> tensor<8x2xcomplex<f32>>
  return %y : tensor<8x2xcomplex<f32>>
}

// -----

// A result whose size isn't the product of its role axes.
func.func @negative_dimension_size(%x: tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  // expected-error @+1 {{output 0's dimension 0 has size 4 but its role axes multiply to 8}}
  %y = distributed.Term "dft"(%x) roles <([i])->([j]) {i=8, j=8}> : (tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %y : tensor<4xcomplex<f32>>
}

// -----

// A dft whose transformed dimensions differ in extent: 8 on the input, 4 on
// the output.
func.func @negative_dft_transformed_extents(%x: tensor<8x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>> {
  // expected-error @+1 {{a dft's transformed input and output dimensions must pair up in order with equal extents}}
  %y = distributed.Term "dft"(%x) roles <([i, k])->([j, k]) {i=8, j=4, k=2}> : (tensor<8x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  return %y : tensor<4x2xcomplex<f32>>
}

// -----

// A dft dimension that mixes a batch axis (on both sides) with a transformed
// axis (on one side).
func.func @negative_dft_mixed_dimension(%x: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  // expected-error @+1 {{input 0 dimension 0 mixes axes on both sides with axes on one side, which a dft doesn't allow}}
  %y = distributed.Term "dft"(%x) roles <([i k])->([j k]) {i=8, j=8, k=2}> : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %y : tensor<16xcomplex<f32>>
}

// -----

// A twiddle needs its row and column dimensions; one dimension has no pair.
func.func @negative_twiddle_rank_one(%x: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  // expected-error @+1 {{a twiddle's roles must be <([a, b])->([a, b])>, followed by batch dimensions}}
  %y = distributed.Term "twiddle"(%x) roles <([i])->([i]) {i=8}> : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %y : tensor<8xcomplex<f32>>
}

// -----

// A twiddle whose output swaps the input's row and column.
func.func @negative_twiddle_swapped_output(%x: tensor<2x2xcomplex<f32>>) -> tensor<2x2xcomplex<f32>> {
  // expected-error @+1 {{a twiddle's roles must be <([a, b])->([a, b])>, followed by batch dimensions}}
  %y = distributed.Term "twiddle"(%x) roles <([i, j])->([j, i]) {i=2, j=2}> : (tensor<2x2xcomplex<f32>>) -> tensor<2x2xcomplex<f32>>
  return %y : tensor<2x2xcomplex<f32>>
}

// -----

// A relayout has no batch: its input and output share no axis.
func.func @negative_relayout_batch(%x: tensor<8x2xcomplex<f32>>) -> tensor<8x2xcomplex<f32>> {
  // expected-error @+1 {{a relayout's input and output share an axis}}
  %y = distributed.Term "relayout"(%x) roles <([i, k])->([j, k]) {i=8, j=8, k=2}> : (tensor<8x2xcomplex<f32>>) -> tensor<8x2xcomplex<f32>>
  return %y : tensor<8x2xcomplex<f32>>
}

// -----

// A relayout that changes the element type.
func.func @negative_relayout_element_type(%x: tensor<8xf32>) -> tensor<8xf64> {
  // expected-error @+1 {{a relayout's input and output have different element types, 'f32' and 'f64'}}
  %y = distributed.Term "relayout"(%x) roles <([i])->([j]) {i=8, j=8}> : (tensor<8xf32>) -> tensor<8xf64>
  return %y : tensor<8xf64>
}

// -----

// Tridiagonals that verify: one column, where the diagonals have the
// right-hand side's roles; three columns along a dimension only the
// right-hand side and output carry; and a system of one row.
func.func @tridiagonal_valid(%b: tensor<8x4xf32>, %b3: tensor<8x4x3xcomplex<f64>>, %d3: tensor<8x4xcomplex<f64>>, %b1: tensor<1x4xf32>, %d1: tensor<1x4xf32>) -> (tensor<8x4xf32>, tensor<8x4x3xcomplex<f64>>, tensor<1x4xf32>) {
  %x = distributed.Term "tridiagonal"(%b, %b, %b, %b) roles <([i, j], [i, j], [i, j], [i, j])->([i, j]) {i=8, j=4}> : (tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x4xf32>
  %x3 = distributed.Term "tridiagonal"(%b3, %d3, %d3, %d3) roles <([i, j, k], [i, j], [i, j], [i, j])->([i, j, k]) {i=8, j=4, k=3}> : (tensor<8x4x3xcomplex<f64>>, tensor<8x4xcomplex<f64>>, tensor<8x4xcomplex<f64>>, tensor<8x4xcomplex<f64>>) -> tensor<8x4x3xcomplex<f64>>
  %x1 = distributed.Term "tridiagonal"(%b1, %d1, %d1, %d1) roles <([i, j], [i, j], [i, j], [i, j])->([i, j]) {i=1, j=4}> : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
  return %x, %x3, %x1 : tensor<8x4xf32>, tensor<8x4x3xcomplex<f64>>, tensor<1x4xf32>
}

// -----

// A tridiagonal without its upper diagonal.
func.func @negative_tridiagonal_three_inputs(%b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{a tridiagonal has four inputs, the right-hand side and the lower, main and upper diagonals, and one output}}
  %x = distributed.Term "tridiagonal"(%b, %b, %b) roles <([i], [i], [i])->([i]) {i=8}> : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %x : tensor<8xf32>
}

// -----

// A tridiagonal whose diagonals' element type differs from the right-hand
// side's.
func.func @negative_tridiagonal_mixed_element_types(%b: tensor<8xcomplex<f32>>, %d: tensor<8xf32>) -> tensor<8xcomplex<f32>> {
  // expected-error @+1 {{a tridiagonal's tensors have one element type}}
  %x = distributed.Term "tridiagonal"(%b, %d, %d, %d) roles <([i], [i], [i], [i])->([i]) {i=8}> : (tensor<8xcomplex<f32>>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xcomplex<f32>>
  return %x : tensor<8xcomplex<f32>>
}

// -----

// A tridiagonal of integers.
func.func @negative_tridiagonal_integer_elements(%b: tensor<8xi32>) -> tensor<8xi32> {
  // expected-error @+1 {{a tridiagonal's elements are floats or complex floats, found 'i32'}}
  %x = distributed.Term "tridiagonal"(%b, %b, %b, %b) roles <([i], [i], [i], [i])->([i]) {i=8}> : (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) -> tensor<8xi32>
  return %x : tensor<8xi32>
}

// -----

// A tridiagonal with a param.
func.func @negative_tridiagonal_param(%b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{a tridiagonal has no params}}
  %x = distributed.Term "tridiagonal"(%b, %b, %b, %b) roles <([i], [i], [i], [i])->([i]) {i=8}> params {pivot = true} : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %x : tensor<8xf32>
}

// -----

// A tridiagonal whose diagonals solve along another axis than the right-hand
// side.
func.func @negative_tridiagonal_system_axis(%b: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // expected-error @+1 {{a tridiagonal's diagonals have the right-hand side's system dimension}}
  %x = distributed.Term "tridiagonal"(%b, %b, %b, %b) roles <([i, j], [j, i], [j, i], [j, i])->([i, j]) {i=8, j=8}> : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %x : tensor<8x8xf32>
}

// -----

// A tridiagonal whose main diagonal has roles of its own.
func.func @negative_tridiagonal_diagonal_roles(%b: tensor<8x4xf32>, %d: tensor<8xf32>) -> tensor<8x4xf32> {
  // expected-error @+1 {{a tridiagonal's three diagonals have the same roles}}
  %x = distributed.Term "tridiagonal"(%b, %b, %d, %b) roles <([i, j], [i, j], [i], [i, j])->([i, j]) {i=8, j=4}> : (tensor<8x4xf32>, tensor<8x4xf32>, tensor<8xf32>, tensor<8x4xf32>) -> tensor<8x4xf32>
  return %x : tensor<8x4xf32>
}

// -----

// A tridiagonal whose diagonals carry an axis the right-hand side lacks.
func.func @negative_tridiagonal_diagonal_axis(%b: tensor<8x4xf32>, %d: tensor<8x2xf32>) -> tensor<8x4xf32> {
  // expected-error @+1 {{a tridiagonal's diagonal dimensions are the right-hand side's dimensions, in order, without its column dimensions}}
  %x = distributed.Term "tridiagonal"(%b, %d, %d, %d) roles <([i, j], [i, k], [i, k], [i, k])->([i, j]) {i=8, j=4, k=2}> : (tensor<8x4xf32>, tensor<8x2xf32>, tensor<8x2xf32>, tensor<8x2xf32>) -> tensor<8x4xf32>
  return %x : tensor<8x4xf32>
}

// -----

// A tridiagonal whose diagonals list the right-hand side's batch dimensions
// out of order.
func.func @negative_tridiagonal_diagonal_order(%b: tensor<8x4x2xf32>, %d: tensor<8x2x4xf32>) -> tensor<8x4x2xf32> {
  // expected-error @+1 {{a tridiagonal's diagonal dimensions are the right-hand side's dimensions, in order, without its column dimensions}}
  %x = distributed.Term "tridiagonal"(%b, %d, %d, %d) roles <([i, j, k], [i, k, j], [i, k, j], [i, k, j])->([i, j, k]) {i=8, j=4, k=2}> : (tensor<8x4x2xf32>, tensor<8x2x4xf32>, tensor<8x2x4xf32>, tensor<8x2x4xf32>) -> tensor<8x4x2xf32>
  return %x : tensor<8x4x2xf32>
}

// -----

// A tridiagonal whose output drops the right-hand side's column dimension.
func.func @negative_tridiagonal_output_roles(%b: tensor<8x3xf32>, %d: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{a tridiagonal's output has the right-hand side's roles}}
  %x = distributed.Term "tridiagonal"(%b, %d, %d, %d) roles <([i, j], [i], [i], [i])->([i]) {i=8, j=3}> : (tensor<8x3xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %x : tensor<8xf32>
}

// -----

// A tridiagonal on a scalar right-hand side, which has no system dimension.
func.func @negative_tridiagonal_scalar(%b: tensor<f32>) -> tensor<f32> {
  // expected-error @+1 {{a tridiagonal's input 0 has no dimensions, though its first is the system dimension}}
  %x = distributed.Term "tridiagonal"(%b, %b, %b, %b) roles <([], [], [], [])->([]) {}> : (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>) -> tensor<f32>
  return %x : tensor<f32>
}
