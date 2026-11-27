// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// The stencil kind's checks on its roles and params.

// A stencil reads one tensor.
func.func @negative_two_inputs(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil has one input and one output}}
  %0 = distributed.Term "stencil"(%a, %b) roles <([i], [i])->([i]) {i=8}> params {radius = 1, steps = 1} : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil keeps its element type.
func.func @negative_element_types_differ(%a: tensor<8xf32>) -> tensor<8xf64> {
  // expected-error@+1 {{a stencil's input and output have different element types}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([i]) {i=8}> params {radius = 1, steps = 1} : (tensor<8xf32>) -> tensor<8xf64>
  return %0 : tensor<8xf64>
}

// -----

// A stencil keeps its axes.
func.func @negative_axes_differ(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's input and output have the same axes in the same dimensions}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([j]) {i=8, j=8}> params {radius = 1, steps = 1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The radius is required.
func.func @negative_no_radius(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's `radius` is an integer of at least 1}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([i]) {i=8}> params {steps = 1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil takes at least one step.
func.func @negative_zero_steps(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's `steps` is an integer of at least 1}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([i]) {i=8}> params {radius = 1, steps = 0} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Params other than the two are rejected.
func.func @negative_extra_param(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's parameters are `radius` and `steps` only}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([i]) {i=8}> params {radius = 1, steps = 1, periodic = true} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The window of all the steps, 2 * radius * steps + 1, must fit in int64.
func.func @negative_window_overflows(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's window of all its steps, 2 * radius * steps + 1, overflows int64}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([i]) {i=8}> params {radius = 4611686018427387904, steps = 1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil's elements are numbers a convolution takes.
func.func @negative_index_elements(%a: tensor<8xindex>) -> tensor<8xindex> {
  // expected-error@+1 {{a stencil's elements are integers, floats or complex floats, found 'index'}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([i]) {i=8}> params {radius = 1, steps = 1} : (tensor<8xindex>) -> tensor<8xindex>
  return %0 : tensor<8xindex>
}
