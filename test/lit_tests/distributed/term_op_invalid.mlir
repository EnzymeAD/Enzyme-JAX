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
