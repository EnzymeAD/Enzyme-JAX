// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// The stencil kind's checks on its roles and params.

// A stencil reads its data and its kernel.
func.func @negative_one_input(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil has two inputs, its data and its kernel, and one output}}
  %0 = distributed.Term "stencil"(%a) roles <([i])->([i]) {i=8}> params {radius = 1, steps = 1} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil keeps its element type.
func.func @negative_element_types_differ(%a: tensor<8xf32>, %k: tensor<3xf32>) -> tensor<8xf64> {
  // expected-error@+1 {{a stencil's data, kernel and output have one element type}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {radius = 1, steps = 1} : (tensor<8xf32>, tensor<3xf32>) -> tensor<8xf64>
  return %0 : tensor<8xf64>
}

// -----

// The kernel has the data's element type.
func.func @negative_kernel_element_type(%a: tensor<8xf32>, %k: tensor<3xf64>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's data, kernel and output have one element type}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {radius = 1, steps = 1} : (tensor<8xf32>, tensor<3xf64>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil keeps its axes.
func.func @negative_axes_differ(%a: tensor<8xf32>, %k: tensor<3xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's data and output have the same axes in the same dimensions}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [k])->([j]) {i=8, j=8, k=3}> params {radius = 1, steps = 1} : (tensor<8xf32>, tensor<3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The radius is required.
func.func @negative_no_radius(%a: tensor<8xf32>, %k: tensor<3xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's `radius` is an integer of at least 1}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {steps = 1} : (tensor<8xf32>, tensor<3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil takes at least one step.
func.func @negative_zero_steps(%a: tensor<8xf32>, %k: tensor<3xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's `steps` is an integer of at least 1}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {radius = 1, steps = 0} : (tensor<8xf32>, tensor<3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Params other than the two are rejected.
func.func @negative_extra_param(%a: tensor<8xf32>, %k: tensor<3xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's parameters are `radius` and `steps` only}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {radius = 1, steps = 1, periodic = true} : (tensor<8xf32>, tensor<3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The window of all the steps, 2 * radius * steps + 1, must fit in int64.
func.func @negative_window_overflows(%a: tensor<8xf32>, %k: tensor<3xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's window of all its steps, 2 * radius * steps + 1, overflows int64}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {radius = 4611686018427387904, steps = 1} : (tensor<8xf32>, tensor<3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil's elements are numbers a convolution takes.
func.func @negative_index_elements(%a: tensor<8xindex>, %k: tensor<3xindex>) -> tensor<8xindex> {
  // expected-error@+1 {{a stencil's elements are integers, floats or complex floats, found 'index'}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {radius = 1, steps = 1} : (tensor<8xindex>, tensor<3xindex>) -> tensor<8xindex>
  return %0 : tensor<8xindex>
}

// -----

// The data has a spatial dimension per kernel dimension, then any batch.
func.func @negative_kernel_rank(%a: tensor<8xf32>, %k: tensor<3x3xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's data has a spatial dimension per kernel dimension, so at least 2 dimensions, found 1}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j, k])->([i]) {i=8, j=3, k=3}> params {radius = 1, steps = 1} : (tensor<8xf32>, tensor<3x3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A stencil has at least one spatial dimension, so its kernel is not a scalar.
func.func @negative_scalar_kernel(%a: tensor<8xf32>, %k: tensor<f32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's kernel has at least one dimension}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [])->([i]) {i=8}> params {radius = 1, steps = 1} : (tensor<8xf32>, tensor<f32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The kernel spans the radius on both sides of each element.
func.func @negative_kernel_extent(%a: tensor<8xf32>, %k: tensor<3xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a stencil's kernel has extent 2 * radius + 1 = 5 in every dimension, found 3 in dimension 0}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i], [j])->([i]) {i=8, j=3}> params {radius = 2, steps = 1} : (tensor<8xf32>, tensor<3xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// The kernel's axes are its own.
func.func @negative_kernel_shares_axis(%a: tensor<3x8xf32>, %k: tensor<3x3xf32>) -> tensor<3x8xf32> {
  // expected-error@+1 {{a stencil's kernel has axes of its own, which neither its data nor its output has}}
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [i, k])->([i, j]) {i=3, j=8, k=3}> params {radius = 1, steps = 1} : (tensor<3x8xf32>, tensor<3x3xf32>) -> tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}
