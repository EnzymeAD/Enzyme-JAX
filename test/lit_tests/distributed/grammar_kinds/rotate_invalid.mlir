// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// The rotate kind's checks on its roles and params.

// A rotate reads one tensor.
func.func @negative_two_inputs(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a rotate has one input and one output}}
  %0 = distributed.Term "rotate"(%a, %b) roles <([i], [i])->([i]) {i=8}> params {amount = 1, dimension = 0} : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A rotate keeps its element type.
func.func @negative_element_types_differ(%a: tensor<8xf32>) -> tensor<8xf64> {
  // expected-error@+1 {{a rotate's input and output have one element type}}
  %0 = distributed.Term "rotate"(%a) roles <([i])->([i]) {i=8}> params {amount = 1, dimension = 0} : (tensor<8xf32>) -> tensor<8xf64>
  return %0 : tensor<8xf64>
}

// -----

// A rotate moves elements within each batch index, so its output has its
// input's roles.
func.func @negative_roles_differ(%a: tensor<8x4xf32>) -> tensor<4x8xf32> {
  // expected-error@+1 {{a rotate's output has its input's roles}}
  %0 = distributed.Term "rotate"(%a) roles <([i, j])->([j, i]) {i=8, j=4}> params {amount = 1, dimension = 0} : (tensor<8x4xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// The rotated dimension is one of the tensor's.
func.func @negative_dimension_out_of_range(%a: tensor<8x4xf32>) -> tensor<8x4xf32> {
  // expected-error@+1 {{a rotate's `dimension` is a dimension of its rank 2 tensor, found 2}}
  %0 = distributed.Term "rotate"(%a) roles <([i, j])->([i, j]) {i=8, j=4}> params {amount = 1, dimension = 2} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// The amount is required.
func.func @negative_no_amount(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a rotate's parameters are the integers `amount` and `dimension`}}
  %0 = distributed.Term "rotate"(%a) roles <([i])->([i]) {i=8}> params {dimension = 0} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The dimension is required.
func.func @negative_no_dimension(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a rotate's parameters are the integers `amount` and `dimension`}}
  %0 = distributed.Term "rotate"(%a) roles <([i])->([i]) {i=8}> params {amount = 1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The amount and the dimension are the only params.
func.func @negative_extra_param(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a rotate's parameters are the integers `amount` and `dimension`}}
  %0 = distributed.Term "rotate"(%a) roles <([i])->([i]) {i=8}> params {amount = 1, dimension = 0, width = 2} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// An amount of 0 is no rotation.
func.func @negative_amount_zero(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a rotate's `amount` is from 1 to 7, one less than dimension 0's extent, found 0}}
  %0 = distributed.Term "rotate"(%a) roles <([i])->([i]) {i=8}> params {amount = 0, dimension = 0} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// An amount of the whole extent is no rotation either; the extent is the
// rotated dimension's.
func.func @negative_amount_whole_extent(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error@+1 {{a rotate's `amount` is from 1 to 7, one less than dimension 1's extent, found 8}}
  %0 = distributed.Term "rotate"(%a) roles <([i, j])->([i, j]) {i=4, j=8}> params {amount = 8, dimension = 1} : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
