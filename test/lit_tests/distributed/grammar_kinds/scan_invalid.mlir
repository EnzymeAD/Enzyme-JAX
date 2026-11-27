// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// The scan family's checks on its roles and params.

// A scan reads one tensor.
func.func @negative_two_inputs(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a scan has 1 input and one output}}
  %0 = distributed.Term "scan"(%a, %b) roles <([i], [i])->([i]) {i=8}> params {monoid = "add"} : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A scan keeps its element type.
func.func @negative_element_types(%a: tensor<8xf32>) -> tensor<8xf64> {
  // expected-error@+1 {{a scan's tensors have one element type}}
  %0 = distributed.Term "scan"(%a) roles <([i])->([i]) {i=8}> params {monoid = "add"} : (tensor<8xf32>) -> tensor<8xf64>
  return %0 : tensor<8xf64>
}

// -----

// The monoid is required.
func.func @negative_no_monoid(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a scan has a `monoid`}}
  %0 = distributed.Term "scan"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Only two monoids are known.
func.func @negative_unknown_monoid(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a scan's `monoid` is "add" or "affine"}}
  %0 = distributed.Term "scan"(%a) roles <([i])->([i]) {i=8}> params {monoid = "max"} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Only a scan is exclusive.
func.func @negative_exclusive_total(%a: tensor<8x4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{a scan_total has no parameter `exclusive` of that type}}
  %0 = distributed.Term "scan_total"(%a) roles <([i, j])->([j]) {i=8, j=4}> params {monoid = "add", exclusive = true} : (tensor<8x4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A combine's output has the scan's two dimensions.
func.func @negative_combine_rank(%e: tensor<4xf32>, %y: tensor<32xf32>) -> tensor<32xf32> {
  // expected-error@+1 {{a scan_combine's tensor position 1 needs at least 2 dimensions}}
  %0 = distributed.Term "scan_combine"(%e, %y) roles <([i], [j])->([j]) {i=4, j=32}> params {monoid = "add"} : (tensor<4xf32>, tensor<32xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// -----

// Batch dimensions have the same axes on every tensor.
func.func @negative_batch_differs(%a: tensor<8x4xf32>) -> tensor<8x4xf32> {
  // expected-error@+1 {{a scan's pair and batch dimensions have the same axes on every tensor}}
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, k]) {i=8, j=4, k=4}> params {monoid = "add"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// An affine pair is one axis of 2.
func.func @negative_pair_extent(%a: tensor<8x4xf32>) -> tensor<8x4xf32> {
  // expected-error@+1 {{an affine scan's pair dimension is one axis of extent 2}}
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=8, j=4}> params {monoid = "affine"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// -----

// A scan keeps its scanned axes.
func.func @negative_scanned_one_sided(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{a scan's scanned dimension has the same axes on both sides}}
  %0 = distributed.Term "scan"(%a) roles <([i])->([j]) {i=8, j=8}> params {monoid = "add"} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A combine writes the scan's dimensions.
func.func @negative_combine_output(%e: tensor<4xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error@+1 {{a scan_combine's output has the scan's dimensions}}
  %0 = distributed.Term "scan_combine"(%e, %y) roles <([i], [j, k])->([j, l]) {i=4, j=4, k=8, l=8}> params {monoid = "add"} : (tensor<4xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// One total per block.
func.func @negative_combine_totals_extent(%e: tensor<2xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error@+1 {{a scan_combine's totals have the extent of the scan's blocks}}
  %0 = distributed.Term "scan_combine"(%e, %y) roles <([i], [j, k])->([j, k]) {i=2, j=4, k=8}> params {monoid = "add"} : (tensor<2xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// A scan's elements are numbers the parts can build identities of.
func.func @negative_index_elements(%a: tensor<8xindex>) -> tensor<8xindex> {
  // expected-error@+1 {{a scan's elements are integers, floats or complex floats, found 'index'}}
  %0 = distributed.Term "scan"(%a) roles <([i])->([i]) {i=8}> params {monoid = "add"} : (tensor<8xindex>) -> tensor<8xindex>
  return %0 : tensor<8xindex>
}
