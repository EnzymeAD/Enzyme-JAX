// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-import-operators %s | FileCheck %s

// Tags distributed-import-operators declines, each warned about with the
// condition it fails and replaced by its decomposition's body, after which
// the decomposition is erased.

// A kind the tags don't name; the warning lists the kinds that have a tag
// reader.
// CHECK-LABEL: func.func @negative_unknown_kind
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_unknown_kind(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-warning @+1 {{unknown kind 'fft'; the tagged kinds are scan, sort and stencil}}
  %0 = stablehlo.composite "enzyme.distributed.fft" %x {composite_attributes = {dimension = 1 : i64}, decomposition = @reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.negate %x : tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// A registered kind that has no tag reader is declined as unknown.
// CHECK-LABEL: func.func @negative_untagged_registered_kind
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_untagged_registered_kind(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-warning @+1 {{unknown kind 'merge_bitonic'}}
  %0 = stablehlo.composite "enzyme.distributed.merge_bitonic" %x {composite_attributes = {dimension = 1 : i64}, decomposition = @reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.negate %x : tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// A version other than 0.
// CHECK-LABEL: func.func @negative_other_version
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_other_version(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-warning @+1 {{version 1, expected 0}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 1 : i64}, decomposition = @reference, version = 1 : i32} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.negate %x : tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// A scan without its `dimension`.
// CHECK-LABEL: func.func @negative_missing_attribute
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_missing_attribute(%x: tensor<4x16xf32>) -> tensor<4x16xf32> {
  // expected-warning @+1 {{missing attribute `dimension`}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {monoid = "add"}, decomposition = @reference} : (tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
func.func private @reference(%x: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = stablehlo.negate %x : tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// An attribute the sort tag doesn't have.
// CHECK-LABEL: func.func @negative_unknown_attribute
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_unknown_attribute(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-warning @+1 {{unknown attribute `stable`; a sort tag's attributes are `dimension`, `descending`}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 1 : i64, stable = true}, decomposition = @reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.negate %x : tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// A `dimension` that isn't an integer.
// CHECK-LABEL: func.func @negative_mistyped_integer
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_mistyped_integer(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-warning @+1 {{`dimension` is an integer}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = "1"}, decomposition = @reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.negate %x : tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// A `descending` that isn't a bool.
// CHECK-LABEL: func.func @negative_mistyped_bool
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_mistyped_bool(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-warning @+1 {{`descending` is a bool}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 1 : i64, descending = 1 : i64}, decomposition = @reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.negate %x : tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// A `monoid` that isn't a string.
// CHECK-LABEL: func.func @negative_mistyped_string
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_mistyped_string(%x: tensor<4x16xf32>) -> tensor<4x16xf32> {
  // expected-warning @+1 {{`monoid` is a string}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 1 : i64, monoid = 1 : i64}, decomposition = @reference} : (tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
func.func private @reference(%x: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = stablehlo.negate %x : tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A sort over a dimension the operand doesn't have.
// CHECK-LABEL: func.func @negative_dimension_out_of_range
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_dimension_out_of_range(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  // expected-warning @+1 {{`dimension` names dimension 2, out of range for rank 2}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 2 : i64}, decomposition = @reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.negate %x : tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}

// -----

// An affine scan whose pair dimension is its scanned one.
// CHECK-LABEL: func.func @negative_dimension_repeated
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_dimension_repeated(%x: tensor<16x2xf32>) -> tensor<16x2xf32> {
  // expected-warning @+1 {{`dimension` and `pair_dimension` both name dimension 1}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 1 : i64, monoid = "affine", pair_dimension = 1 : i64}, decomposition = @reference} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
func.func private @reference(%x: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = stablehlo.negate %x : tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// -----

// A batch dimension whose extent differs on the result.
// CHECK-LABEL: func.func @negative_batch_extent_differs
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_batch_extent_differs(%x: tensor<4x16xf32>) -> tensor<5x16xf32> {
  // expected-warning @+1 {{batch dimension 0 has extent 4 on the input but 5 on the result}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 1 : i64, monoid = "add"}, decomposition = @reference} : (tensor<4x16xf32>) -> tensor<5x16xf32>
  return %0 : tensor<5x16xf32>
}
func.func private @reference(%x: tensor<4x16xf32>) -> tensor<5x16xf32> {
  %c = stablehlo.constant dense<0.0> : tensor<5x16xf32>
  %0 = stablehlo.negate %c : tensor<5x16xf32>
  return %0 : tensor<5x16xf32>
}

// -----

// A scanned dimension whose extent differs on the result.
// CHECK-LABEL: func.func @negative_own_extent_differs
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_own_extent_differs(%x: tensor<4x16xf32>) -> tensor<4x8xf32> {
  // expected-warning @+1 {{dimension 1 has extent 16 on the input but 8 on the result}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 1 : i64, monoid = "add"}, decomposition = @reference} : (tensor<4x16xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
func.func private @reference(%x: tensor<4x16xf32>) -> tensor<4x8xf32> {
  %c = stablehlo.constant dense<0.0> : tensor<4x8xf32>
  %0 = stablehlo.negate %c : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// A float sort, declined until the sort base cases order NaNs as JAX does.
// CHECK-LABEL: func.func @negative_float_sort
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_float_sort(%x: tensor<4x16xf32>) -> tensor<4x16xf32> {
  // expected-warning @+1 {{float sorts are not imported until the sort base cases order NaNs and signed zeros as JAX does}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 1 : i64}, decomposition = @reference} : (tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
func.func private @reference(%x: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = stablehlo.negate %x : tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A complex sort: complex elements have no order.
// CHECK-LABEL: func.func @negative_complex_sort
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_complex_sort(%x: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  // expected-warning @+1 {{the sort kind orders integers, found complex<f32>}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @reference} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
func.func private @reference(%x: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.negate %x : tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A scan over a monoid the kind doesn't have.
// CHECK-LABEL: func.func @negative_unknown_monoid
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_unknown_monoid(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+1 {{`monoid` is "add" or "affine", found "mul"}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 0 : i64, monoid = "mul"}, decomposition = @reference} : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}
func.func private @reference(%x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = stablehlo.negate %x : tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// An affine scan whose pair dimension doesn't have extent 2.
// CHECK-LABEL: func.func @negative_pair_extent
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_pair_extent(%x: tensor<16x3xf32>) -> tensor<16x3xf32> {
  // expected-warning @+1 {{the pair dimension has extent 3, expected 2}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 0 : i64, monoid = "affine", pair_dimension = 1 : i64}, decomposition = @reference} : (tensor<16x3xf32>) -> tensor<16x3xf32>
  return %0 : tensor<16x3xf32>
}
func.func private @reference(%x: tensor<16x3xf32>) -> tensor<16x3xf32> {
  %0 = stablehlo.negate %x : tensor<16x3xf32>
  return %0 : tensor<16x3xf32>
}

// -----

// A `pair_dimension` on an add scan.
// CHECK-LABEL: func.func @negative_pair_without_affine
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_pair_without_affine(%x: tensor<16x2xf32>) -> tensor<16x2xf32> {
  // expected-warning @+1 {{unknown attribute `pair_dimension`}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 0 : i64, monoid = "add", pair_dimension = 1 : i64}, decomposition = @reference} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
func.func private @reference(%x: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = stablehlo.negate %x : tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// -----

// A `dimensions` that isn't a list of integers.
// CHECK-LABEL: func.func @negative_mistyped_list
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_mistyped_list(%x: tensor<32x4xf32>, %k: tensor<3xf32>) -> tensor<32x4xf32> {
  // expected-warning @+1 {{`dimensions` is a list of integers}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = 0 : i64, steps = 1 : i64}, decomposition = @reference} : (tensor<32x4xf32>, tensor<3xf32>) -> tensor<32x4xf32>
  return %0 : tensor<32x4xf32>
}
func.func private @reference(%x: tensor<32x4xf32>, %k: tensor<3xf32>) -> tensor<32x4xf32> {
  %0 = stablehlo.negate %x : tensor<32x4xf32>
  return %0 : tensor<32x4xf32>
}

// -----

// A stencil naming one dimension twice.
// CHECK-LABEL: func.func @negative_stencil_dimension_repeated
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_dimension_repeated(%x: tensor<32x32xf32>, %k: tensor<3x3xf32>) -> tensor<32x32xf32> {
  // expected-warning @+1 {{`dimensions` names dimension 0 twice}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [0, 0], steps = 1 : i64}, decomposition = @reference} : (tensor<32x32xf32>, tensor<3x3xf32>) -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}
func.func private @reference(%x: tensor<32x32xf32>, %k: tensor<3x3xf32>) -> tensor<32x32xf32> {
  %0 = stablehlo.negate %x : tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// -----

// A stencil naming no dimension.
// CHECK-LABEL: func.func @negative_stencil_no_dimensions
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_no_dimensions(%x: tensor<32x32xf32>, %k: tensor<3x3xf32>) -> tensor<32x32xf32> {
  // expected-warning @+1 {{`dimensions` names at least one dimension}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [], steps = 1 : i64}, decomposition = @reference} : (tensor<32x32xf32>, tensor<3x3xf32>) -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}
func.func private @reference(%x: tensor<32x32xf32>, %k: tensor<3x3xf32>) -> tensor<32x32xf32> {
  %0 = stablehlo.negate %x : tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// -----

// A kernel whose rank isn't the number of spatial dimensions.
// CHECK-LABEL: func.func @negative_stencil_kernel_rank
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_kernel_rank(%x: tensor<32x32xf32>, %k: tensor<3x3xf32>) -> tensor<32x32xf32> {
  // expected-warning @+1 {{the kernel has rank 2, expected one dimension per spatial dimension, 1}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [0], steps = 1 : i64}, decomposition = @reference} : (tensor<32x32xf32>, tensor<3x3xf32>) -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}
func.func private @reference(%x: tensor<32x32xf32>, %k: tensor<3x3xf32>) -> tensor<32x32xf32> {
  %0 = stablehlo.negate %x : tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// -----

// A kernel whose extents differ.
// CHECK-LABEL: func.func @negative_stencil_kernel_not_square
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_kernel_not_square(%x: tensor<32x32xf32>, %k: tensor<3x5xf32>) -> tensor<32x32xf32> {
  // expected-warning @+1 {{the kernel has extent 2 r + 1, for a radius r of at least 1, in every dimension, found 3x5}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [0, 1], steps = 1 : i64}, decomposition = @reference} : (tensor<32x32xf32>, tensor<3x5xf32>) -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}
func.func private @reference(%x: tensor<32x32xf32>, %k: tensor<3x5xf32>) -> tensor<32x32xf32> {
  %0 = stablehlo.negate %x : tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// -----

// A kernel of even extent.
// CHECK-LABEL: func.func @negative_stencil_kernel_even
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_kernel_even(%x: tensor<32xf32>, %k: tensor<4xf32>) -> tensor<32xf32> {
  // expected-warning @+1 {{found 4}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [0], steps = 1 : i64}, decomposition = @reference} : (tensor<32xf32>, tensor<4xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}
func.func private @reference(%x: tensor<32xf32>, %k: tensor<4xf32>) -> tensor<32xf32> {
  %0 = stablehlo.negate %x : tensor<32xf32>
  return %0 : tensor<32xf32>
}

// -----

// A kernel of radius 0.
// CHECK-LABEL: func.func @negative_stencil_kernel_radius_zero
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_kernel_radius_zero(%x: tensor<32xf32>, %k: tensor<1xf32>) -> tensor<32xf32> {
  // expected-warning @+1 {{found 1}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [0], steps = 1 : i64}, decomposition = @reference} : (tensor<32xf32>, tensor<1xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}
func.func private @reference(%x: tensor<32xf32>, %k: tensor<1xf32>) -> tensor<32xf32> {
  %0 = stablehlo.negate %x : tensor<32xf32>
  return %0 : tensor<32xf32>
}

// -----

// A stencil of no steps.
// CHECK-LABEL: func.func @negative_stencil_steps_below_one
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_steps_below_one(%x: tensor<32xf32>, %k: tensor<3xf32>) -> tensor<32xf32> {
  // expected-warning @+1 {{`steps` is 0, expected at least 1}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [0], steps = 0 : i64}, decomposition = @reference} : (tensor<32xf32>, tensor<3xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}
func.func private @reference(%x: tensor<32xf32>, %k: tensor<3xf32>) -> tensor<32xf32> {
  %0 = stablehlo.negate %x : tensor<32xf32>
  return %0 : tensor<32xf32>
}

// -----

// A stencil whose halo over all its steps overflows int64.
// CHECK-LABEL: func.func @negative_stencil_steps_overflow
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_stencil_steps_overflow(%x: tensor<32xf32>, %k: tensor<3xf32>) -> tensor<32xf32> {
  // expected-warning @+1 {{the halo of all the steps, 2 * radius * steps + 1 elements, overflows int64}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [0], steps = 9223372036854775807 : i64}, decomposition = @reference} : (tensor<32xf32>, tensor<3xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}
func.func private @reference(%x: tensor<32xf32>, %k: tensor<3xf32>) -> tensor<32xf32> {
  %0 = stablehlo.negate %x : tensor<32xf32>
  return %0 : tensor<32xf32>
}

// -----

// A sort tag with two operands, as a key/value sort would have.
// CHECK-LABEL: func.func @negative_operand_count
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_operand_count(%x: tensor<16xi32>, %y: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{expected 1 operand and one result}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x, %y {composite_attributes = {dimension = 0 : i64}, decomposition = @reference} : (tensor<16xi32>, tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @reference(%x: tensor<16xi32>, %y: tensor<16xi32>) -> tensor<16xi32> {
  %0 = stablehlo.negate %x : tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A tag on a dynamically shaped tensor.
// CHECK-LABEL: func.func @negative_dynamic_shape
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_dynamic_shape(%x: tensor<?xi32>) -> tensor<?xi32> {
  // expected-warning @+1 {{its operands and result are statically shaped tensors}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @reference} : (tensor<?xi32>) -> tensor<?xi32>
  return %0 : tensor<?xi32>
}
func.func private @reference(%x: tensor<?xi32>) -> tensor<?xi32> {
  %0 = stablehlo.negate %x : tensor<?xi32>
  return %0 : tensor<?xi32>
}

// -----

// A tag whose operand and result element types differ.
// CHECK-LABEL: func.func @negative_element_types_differ
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.convert
// CHECK-NOT: @reference
func.func @negative_element_types_differ(%x: tensor<16xf32>) -> tensor<16xf64> {
  // expected-warning @+1 {{its operands and result have one element type}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 0 : i64, monoid = "add"}, decomposition = @reference} : (tensor<16xf32>) -> tensor<16xf64>
  return %0 : tensor<16xf64>
}
func.func private @reference(%x: tensor<16xf32>) -> tensor<16xf64> {
  %0 = stablehlo.convert %x : (tensor<16xf32>) -> tensor<16xf64>
  return %0 : tensor<16xf64>
}

// -----

// A declined tag's decomposition holding another tag: the inner tag is
// imported once the outer decomposition is inlined.
// CHECK-LABEL: func.func @declined_nested_tag
// CHECK-NOT: stablehlo.composite
// CHECK: distributed.Term "sort"
// CHECK-NOT: @outer_reference
// CHECK-NOT: @inner_reference
func.func @declined_nested_tag(%x: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{version 2, expected 0}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @outer_reference, version = 2 : i32} : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @outer_reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @inner_reference} : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @inner_reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  return %x : tensor<16xi32>
}

// -----

// A composite outside the enzyme.distributed namespace is left alone.
// CHECK-LABEL: func.func @other_composite_untouched
// CHECK: stablehlo.composite "other.sort"
// CHECK: func.func private @reference
func.func @other_composite_untouched(%x: tensor<16xi32>) -> tensor<16xi32> {
  %0 = stablehlo.composite "other.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @reference} : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  return %x : tensor<16xi32>
}

// -----

// A declined tag whose decomposition is a declaration can't be inlined.
func.func @negative_declaration_decomposition(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+2 {{float sorts are not imported}}
  // expected-error @+1 {{can't inline the decomposition @reference of a declined tag: it has no body or more than one block}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @reference} : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}
func.func private @reference(%x: tensor<16xf32>) -> tensor<16xf32>

// -----

// An affine scan whose scanned dimension is out of range is reported as `dimension`.
// CHECK-LABEL: func.func @negative_affine_dimension_out_of_range
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_affine_dimension_out_of_range(%x: tensor<16x2xf32>) -> tensor<16x2xf32> {
  // expected-warning @+1 {{`dimension` names dimension 2, out of range for rank 2}}
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 2 : i64, monoid = "affine", pair_dimension = 1 : i64}, decomposition = @reference} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
func.func private @reference(%x: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = stablehlo.negate %x : tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// -----

// An unsigned `dimension` beyond the int64 range.
// CHECK-LABEL: func.func @negative_integer_out_of_range
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_integer_out_of_range(%x: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{`dimension` doesn't fit in an int64}}
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 18446744073709551615 : ui64}, decomposition = @reference} : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  %0 = stablehlo.negate %x : tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// An unsigned `dimensions` entry beyond the int64 range.
// CHECK-LABEL: func.func @negative_list_entry_out_of_range
// CHECK-NOT: stablehlo.composite
// CHECK: stablehlo.negate
// CHECK-NOT: @reference
func.func @negative_list_entry_out_of_range(%x: tensor<32xf32>, %k: tensor<3xf32>) -> tensor<32xf32> {
  // expected-warning @+1 {{`dimensions` has an entry that doesn't fit in an int64}}
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [18446744073709551615 : ui64], steps = 1 : i64}, decomposition = @reference} : (tensor<32xf32>, tensor<3xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}
func.func private @reference(%x: tensor<32xf32>, %k: tensor<3xf32>) -> tensor<32xf32> {
  %0 = stablehlo.negate %x : tensor<32xf32>
  return %0 : tensor<32xf32>
}
