// RUN: enzymexlamlir-opt --split-input-file --distributed-import-operators %s | FileCheck %s

// distributed-import-operators turns each enzyme.distributed.<kind> tag into a
// distributed.Term with the kind's dimensions first and batch after, between
// glue that restores the tag's layout, and erases the decompositions left
// unused.

// A sort along the last dimension: the term sorts dimension 0, so the data is
// transposed there and back, and the other dimension is batch.
// CHECK-LABEL: func.func @sort_batch_before
// CHECK-SAME: (%[[X:.*]]: tensor<4x16xi32>)
// CHECK: %[[T:.*]] = stablehlo.transpose %[[X]], dims = [1, 0]
// CHECK: %[[S:.*]] = distributed.Term "sort"(%[[T]]) roles <([i, j])->([i, j]) {i=16, j=4}> :
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [1, 0]
// CHECK: return %[[R]]
// CHECK-NOT: @sort_reference
func.func @sort_batch_before(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 1 : i64}, decomposition = @sort_reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @sort_reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  return %x : tensor<4x16xi32>
}

// -----

// A descending sort along dimension 0, batch after: no transpose.
// CHECK-LABEL: func.func @sort_batch_after_descending
// CHECK-SAME: (%[[X:.*]]: tensor<16x4xi32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[S:.*]] = distributed.Term "sort"(%[[X]]) roles <([i, j])->([i, j]) {i=16, j=4}> params {descending = true}
// CHECK-NOT: stablehlo.transpose
// CHECK: return %[[S]]
func.func @sort_batch_after_descending(%x: tensor<16x4xi32>) -> tensor<16x4xi32> {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64, descending = true}, decomposition = @sort_reference} : (tensor<16x4xi32>) -> tensor<16x4xi32>
  return %0 : tensor<16x4xi32>
}
func.func private @sort_reference(%x: tensor<16x4xi32>) -> tensor<16x4xi32> {
  return %x : tensor<16x4xi32>
}

// -----

// A batch dimension of extent 1 is reshaped away and back.
// CHECK-LABEL: func.func @sort_unit_batch
// CHECK: %[[T:.*]] = stablehlo.transpose %{{.*}}, dims = [1, 0] : (tensor<1x16xi32>) -> tensor<16x1xi32>
// CHECK: %[[D:.*]] = stablehlo.reshape %[[T]] : (tensor<16x1xi32>) -> tensor<16xi32>
// CHECK: %[[S:.*]] = distributed.Term "sort"(%[[D]]) roles <([i])->([i]) {i=16}>
// CHECK: %[[A:.*]] = stablehlo.reshape %[[S]] : (tensor<16xi32>) -> tensor<16x1xi32>
// CHECK: %[[R:.*]] = stablehlo.transpose %[[A]], dims = [1, 0] : (tensor<16x1xi32>) -> tensor<1x16xi32>
// CHECK: return %[[R]]
func.func @sort_unit_batch(%x: tensor<1x16xi32>) -> tensor<1x16xi32> {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 1 : i64}, decomposition = @sort_reference} : (tensor<1x16xi32>) -> tensor<1x16xi32>
  return %0 : tensor<1x16xi32>
}
func.func private @sort_reference(%x: tensor<1x16xi32>) -> tensor<1x16xi32> {
  return %x : tensor<1x16xi32>
}

// -----

// An add scan with batch on both sides of the scanned dimension; batch keeps
// its order after it.
// CHECK-LABEL: func.func @scan_add_batch_around
// CHECK: %[[T:.*]] = stablehlo.transpose %{{.*}}, dims = [1, 0, 2]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[T]]) roles <([i, j, k])->([i, j, k]) {i=16, j=4, k=8}> params {monoid = "add"}
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [1, 0, 2]
// CHECK: return %[[R]]
func.func @scan_add_batch_around(%x: tensor<4x16x8xf32>) -> tensor<4x16x8xf32> {
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 1 : i64, monoid = "add", exclusive = false}, decomposition = @scan_reference} : (tensor<4x16x8xf32>) -> tensor<4x16x8xf32>
  return %0 : tensor<4x16x8xf32>
}
func.func private @scan_reference(%x: tensor<4x16x8xf32>) -> tensor<4x16x8xf32> {
  return %x : tensor<4x16x8xf32>
}

// -----

// An affine scan: the pair dimension follows the scanned one, batch after.
// CHECK-LABEL: func.func @scan_affine_pair
// CHECK: %[[T:.*]] = stablehlo.transpose %{{.*}}, dims = [1, 2, 0]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[T]]) roles <([i, j, k])->([i, j, k]) {i=16, j=2, k=4}> params {monoid = "affine"}
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [2, 0, 1]
// CHECK: return %[[R]]
func.func @scan_affine_pair(%x: tensor<4x16x2xf32>) -> tensor<4x16x2xf32> {
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 1 : i64, monoid = "affine", pair_dimension = 2 : i64}, decomposition = @scan_reference} : (tensor<4x16x2xf32>) -> tensor<4x16x2xf32>
  return %0 : tensor<4x16x2xf32>
}
func.func private @scan_reference(%x: tensor<4x16x2xf32>) -> tensor<4x16x2xf32> {
  return %x : tensor<4x16x2xf32>
}

// -----

// An exclusive reverse scan: an exclusive scan between two reverses of the
// scanned dimension.
// CHECK-LABEL: func.func @scan_exclusive_reverse
// CHECK: %[[F:.*]] = stablehlo.reverse %{{.*}}, dims = [0]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[F]]) roles <([i, j])->([i, j]) {i=16, j=4}> params {exclusive = true, monoid = "add"}
// CHECK: %[[R:.*]] = stablehlo.reverse %[[S]], dims = [0]
// CHECK: return %[[R]]
func.func @scan_exclusive_reverse(%x: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %0 = stablehlo.composite "enzyme.distributed.scan" %x {composite_attributes = {dimension = 0 : i64, monoid = "add", exclusive = true, reverse = true}, decomposition = @scan_reference} : (tensor<16x4xf32>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}
func.func private @scan_reference(%x: tensor<16x4xf32>) -> tensor<16x4xf32> {
  return %x : tensor<16x4xf32>
}

// -----

// A 2-D stencil over the trailing dimensions of batched data, in the order
// `dimensions` gives; the kernel keeps its layout.
// CHECK-LABEL: func.func @stencil_batch_before
// CHECK-SAME: (%[[X:.*]]: tensor<8x32x16xf32>, %[[K:.*]]: tensor<3x3xf32>)
// CHECK: %[[T:.*]] = stablehlo.transpose %[[X]], dims = [2, 1, 0]
// CHECK: %[[S:.*]] = distributed.Term "stencil"(%[[T]], %[[K]]) roles <([i, j, k], [l, m])->([i, j, k]) {i=16, j=32, k=8, l=3, m=3}> params {radius = 1 : i64, steps = 2 : i64}
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [2, 1, 0]
// CHECK: return %[[R]]
func.func @stencil_batch_before(%x: tensor<8x32x16xf32>, %k: tensor<3x3xf32>) -> tensor<8x32x16xf32> {
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [2, 1], steps = 2 : i64}, decomposition = @stencil_reference} : (tensor<8x32x16xf32>, tensor<3x3xf32>) -> tensor<8x32x16xf32>
  return %0 : tensor<8x32x16xf32>
}
func.func private @stencil_reference(%x: tensor<8x32x16xf32>, %k: tensor<3x3xf32>) -> tensor<8x32x16xf32> {
  return %x : tensor<8x32x16xf32>
}

// -----

// A stencil of radius 2 whose `dimensions` is a dense array, as a NumPy
// array writes it, with batch after.
// CHECK-LABEL: func.func @stencil_dense_dimensions
// CHECK: distributed.Term "stencil"(%{{.*}}, %{{.*}}) roles <([i, j], [k])->([i, j]) {i=32, j=4, k=5}> params {radius = 2 : i64, steps = 1 : i64}
func.func @stencil_dense_dimensions(%x: tensor<32x4xf32>, %k: tensor<5xf32>) -> tensor<32x4xf32> {
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = dense<[0]> : tensor<1xi64>, steps = 1 : i64}, decomposition = @stencil_reference} : (tensor<32x4xf32>, tensor<5xf32>) -> tensor<32x4xf32>
  return %0 : tensor<32x4xf32>
}
func.func private @stencil_reference(%x: tensor<32x4xf32>, %k: tensor<5xf32>) -> tensor<32x4xf32> {
  return %x : tensor<32x4xf32>
}

// -----

// A tag in a private callee, as JAX emits it, is imported there.
// CHECK-LABEL: func.func private @callee
// CHECK-NOT: stablehlo.composite
// CHECK: distributed.Term "sort"
// CHECK-NOT: @sort_reference
func.func @tag_in_callee(%x: tensor<16xi32>) -> tensor<16xi32> {
  %0 = call @callee(%x) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @callee(%x: tensor<16xi32>) -> tensor<16xi32> {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @sort_reference} : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @sort_reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  return %x : tensor<16xi32>
}

// -----

// A decomposition still called elsewhere is kept.
// CHECK-LABEL: func.func @decomposition_kept
// CHECK: distributed.Term "sort"
// CHECK: call @sort_reference
// CHECK: func.func private @sort_reference
func.func @decomposition_kept(%x: tensor<16xi32>) -> (tensor<16xi32>, tensor<16xi32>) {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @sort_reference} : (tensor<16xi32>) -> tensor<16xi32>
  %1 = call @sort_reference(%x) : (tensor<16xi32>) -> tensor<16xi32>
  return %0, %1 : tensor<16xi32>, tensor<16xi32>
}
func.func private @sort_reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  return %x : tensor<16xi32>
}

// -----

// The tag's sdy.sharding is not carried over to the term.
sdy.mesh @mesh = <["x"=2]>
// CHECK-LABEL: func.func @sharding_dropped
// CHECK: distributed.Term "sort"
// CHECK-NOT: sdy.sharding
// CHECK: return
func.func @sharding_dropped(%x: tensor<16xi32>) -> tensor<16xi32> {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @sort_reference, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @sort_reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  return %x : tensor<16xi32>
}

// -----

// A decomposition called only by another tag's decomposition is erased once
// that one is.
// CHECK-LABEL: func.func @decomposition_called_by_decomposition
// CHECK-NOT: @outer_reference
// CHECK-NOT: @inner_reference
func.func @decomposition_called_by_decomposition(%x: tensor<16xi32>) -> (tensor<16xi32>, tensor<16xi32>) {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @outer_reference} : (tensor<16xi32>) -> tensor<16xi32>
  %1 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 0 : i64}, decomposition = @inner_reference} : (tensor<16xi32>) -> tensor<16xi32>
  return %0, %1 : tensor<16xi32>, tensor<16xi32>
}
func.func private @outer_reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  %0 = call @inner_reference(%x) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}
func.func private @inner_reference(%x: tensor<16xi32>) -> tensor<16xi32> {
  return %x : tensor<16xi32>
}

// -----

// Integer attributes of unsigned and narrow types, as NumPy scalars give
// them, are read by value.
// CHECK-LABEL: func.func @unsigned_attributes
// CHECK: distributed.Term "stencil"(%{{.*}}, %{{.*}}) roles <([i, j], [k])->([i, j]) {i=16, j=4, k=3}> params {radius = 1 : i64, steps = 2 : i64}
func.func @unsigned_attributes(%x: tensor<4x16xf32>, %k: tensor<3xf32>) -> tensor<4x16xf32> {
  %0 = stablehlo.composite "enzyme.distributed.stencil" %x, %k {composite_attributes = {dimensions = [1 : ui32], steps = 2 : ui32}, decomposition = @stencil_reference} : (tensor<4x16xf32>, tensor<3xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
func.func private @stencil_reference(%x: tensor<4x16xf32>, %k: tensor<3xf32>) -> tensor<4x16xf32> {
  return %x : tensor<4x16xf32>
}

// -----

// A sort whose `dimension` is a ui32.
// CHECK-LABEL: func.func @unsigned_dimension
// CHECK: distributed.Term "sort"(%{{.*}}) roles <([i, j])->([i, j]) {i=16, j=4}> :
func.func @unsigned_dimension(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = stablehlo.composite "enzyme.distributed.sort" %x {composite_attributes = {dimension = 1 : ui32}, decomposition = @sort_reference} : (tensor<4x16xi32>) -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
func.func private @sort_reference(%x: tensor<4x16xi32>) -> tensor<4x16xi32> {
  return %x : tensor<4x16xi32>
}
