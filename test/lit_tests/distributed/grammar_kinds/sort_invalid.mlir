// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// The sort family's checks on its roles and params, through program-form
// terms (the GrammarTerm verifier runs the same checks).

// A sort reads one tensor.
func.func @negative_two_inputs(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a sort has one input and one output}}
  %0 = distributed.Term "sort"(%a, %b) roles <([i], [i])->([i]) {i=8}> : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A sort keeps its element type.
func.func @negative_element_types_differ(%a: tensor<8xf32>) -> tensor<8xf64> {
  // expected-error@+1 {{a sort's input and output have different element types, 'f32' and 'f64'}}
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf64>
  return %0 : tensor<8xf64>
}

// -----

// The direction is a bool.
func.func @negative_descending_not_bool(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a sort's `descending` must be a bool}}
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> params {descending = 1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The number of flip dimensions is not negative.
func.func @negative_flip_count_negative(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a merge_bitonic's `flip_dimensions` must be an integer of at least 0}}
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i])->([i]) {i=8}> params {flip_dimensions = -1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Params other than the two are rejected.
func.func @negative_unknown_param(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a sort has no parameter `stable`: its parameters are `descending` and `flip_dimensions`}}
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> params {stable = true} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// One flip dimension needs a second dimension.
func.func @negative_flip_dimension_missing(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a sort with 1 flip dimensions has the same number of dimensions on both sides, more than its flip dimensions}}
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> params {flip_dimensions = 1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A flip count near the int64 limit is compared with the rank, never added to.
func.func @negative_flip_count_huge(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a sort with 9223372036854775807 flip dimensions has the same number of dimensions on both sides, more than its flip dimensions}}
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> params {flip_dimensions = 9223372036854775807} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Complex numbers have no order to sort by.
func.func @negative_complex_elements(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  // expected-error@+1 {{a merge_bitonic's elements are ordered, so they are integers or floats, found 'complex<f32>'}}
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// The ordered dimension keeps its extent.
func.func @negative_ordered_extents_differ(%a: tensor<8xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{a sort's dimension 0 has different extents on its input and output}}
  %0 = distributed.Term "sort"(%a) roles <([i])->([j]) {i=8, j=4}> : (tensor<8xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// The ordered dimension shares all its axes or none.
func.func @negative_ordered_partly_shared(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a sort's dimension 0 has the same axes on both sides or shares none}}
  %0 = distributed.Term "sort"(%a) roles <([ij])->([ik]) {i=2, j=4, k=4}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A compare-exchange is across two halves.
func.func @negative_swap_extent(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{a srt_swap's dimension 0 has extent 2, found 4}}
  %0 = distributed.Term "srt_swap"(%a) roles <([i])->([i]) {i=4}> : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A flip dimension is one axis of extent 2.
func.func @negative_flip_extent(%a: tensor<8x4xf32>) -> tensor<8x4xf32> {
  // expected-error@+1 {{a sort's flip dimension 1 is one axis of extent 2}}
  %0 = distributed.Term "sort"(%a) roles <([i, j])->([i, j]) {i=8, j=4}> params {flip_dimensions = 1} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A batch dimension is carried through unchanged.
func.func @negative_batch_one_sided(%a: tensor<8x4xf32>) -> tensor<8x4xf32> {
  // expected-error@+1 {{a sort's dimension 1 has the same axes on both sides}}
  %0 = distributed.Term "sort"(%a) roles <([i, j])->([i, k]) {i=8, j=4, k=4}> : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}
