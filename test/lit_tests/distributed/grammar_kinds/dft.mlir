// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=check-parts %s -o /dev/null 2>&1 | count 0
// RUN: not enzymexlamlir-opt --verify-each --split-input-file "--distributed-lower-grammar-term=check-parts mutate=part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART
// RUN: not enzymexlamlir-opt --verify-each --split-input-file "--distributed-lower-grammar-term=check-parts mutate=drop-part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DROP
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=mutate=lowering %s | FileCheck %s --check-prefix=MUTATED

// The base case of the dft kind lowers each term to one fft over its
// transformed digits, with reshapes and transposes only where the local digit
// order needs them.
//
// Each case is checked for the lowered program and for the parts the kind
// reports. check-parts requires the two to agree, and mutate=part and
// mutate=drop-part show that it notices when they don't, once per case:
// PART expects each case's altered first part, DROP each case's part count.
// mutate=lowering adds a complex one to each case's lowered output (MUTATED).

// Natural order with the transformed dimension minor: a single fft, no transpose.
// The held batch digit is not in the local tensor.
// PART: error: part 0 differs from the lowering: kernel stablehlo.fft with different shapes
// DROP: error: parts has 0 entries, but lowering emits 1{{$}}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x8xcomplex<f32>>)
// CHECK-NOT: stablehlo.transpose
// CHECK-NOT: stablehlo.reshape
// CHECK: %[[RESULT:.*]] = stablehlo.fft %[[ARG]], type = FFT, length = [8]
// CHECK-NEXT: return %[[RESULT]]
// PARTS: part stablehlo.fft (tensor<2x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>) {fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type FFT>}
// MUTATED-LABEL: func.func private @main_per_device
// MUTATED: %[[RESULT:.*]] = stablehlo.fft
// MUTATED: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<2x8xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[RESULT]], %[[ONE]]
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @dft_natural_order_single_fft(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// The transformed dimension is major: the local tensor is transposed to put its
// digits last, and back after the fft.
// PART: error: part 0 differs from the lowering: kernel stablehlo.transpose with different shapes
// DROP: error: parts has 2 entries, but lowering emits 3{{$}}
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED: %[[FFT:.*]] = stablehlo.fft
// MUTATED: %[[BACK:.*]] = stablehlo.transpose %[[FFT]]
// MUTATED: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<8x2xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[BACK]], %[[ONE]]
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<8x2xcomplex<f32>>)
// CHECK: %[[IN:.*]] = stablehlo.transpose %[[ARG]], dims = [1, 0]
// CHECK-NEXT: %[[FFT:.*]] = stablehlo.fft %[[IN]], type = FFT, length = [8]
// CHECK-NEXT: %[[OUT:.*]] = stablehlo.transpose %[[FFT]], dims = [1, 0]
// CHECK-NEXT: return %[[OUT]]
// PARTS-NEXT: part stablehlo.transpose (tensor<8x2xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>) {permutation = array<i64: 1, 0>}
// PARTS-NEXT: part stablehlo.fft (tensor<2x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>) {fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type FFT>}
// PARTS-NEXT: part stablehlo.transpose (tensor<2x8xcomplex<f32>>) -> (tensor<8x2xcomplex<f32>>) {permutation = array<i64: 1, 0>}
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @dft_transformed_major_transposes(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 8 : !a8
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<8><8, 1>
  %pi = axis.product(%fi : !f8)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f8, %fj : !f4) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<8>, %pj : !axis.factor_group<4>, %pk : !axis.factor_group<8>) roles <([i, j])->([k, j]) {i=8, j=4, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fk : !f8, %fj : !f4) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// The inverse transform is an IFFT.
// PART: error: part 0 differs from the lowering: kernel stablehlo.fft with different shapes
// DROP: error: parts has 0 entries, but lowering emits 1{{$}}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x8xcomplex<f32>>)
// CHECK: stablehlo.fft %[[ARG]], type = IFFT, length = [8]
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED: %[[RESULT:.*]] = stablehlo.fft {{.*}} type = IFFT
// MUTATED: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<2x8xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[RESULT]], %[[ONE]]
// PARTS-NEXT: part stablehlo.fft (tensor<2x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>) {fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type IFFT>}
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @dft_inverse(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> params {inverse = true} {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// Two transformed dimensions of two digits each: the digits are split apart,
// merged per dimension, and transformed together with fft_length [8, 8].
// PART: error: part 0 differs from the lowering: kernel stablehlo.reshape with different shapes
// DROP: error: parts has 4 entries, but lowering emits 5{{$}}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x8x8xcomplex<f32>>)
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[ARG]] : {{.*}} -> tensor<2x4x4x2xcomplex<f32>>
// CHECK-NEXT: %[[MERGED:.*]] = stablehlo.reshape %[[SPLIT]] : {{.*}} -> tensor<8x8xcomplex<f32>>
// CHECK-NEXT: %[[FFT:.*]] = stablehlo.fft %[[MERGED]], type = FFT, length = [8, 8]
// CHECK-NEXT: %[[BACK:.*]] = stablehlo.reshape %[[FFT]] : {{.*}} -> tensor<2x4x4x2xcomplex<f32>>
// CHECK-NEXT: %[[OUT:.*]] = stablehlo.reshape %[[BACK]] : {{.*}} -> tensor<1x8x8xcomplex<f32>>
// CHECK-NEXT: return %[[OUT]]
// PARTS-NEXT: part stablehlo.reshape (tensor<1x8x8xcomplex<f32>>) -> (tensor<2x4x4x2xcomplex<f32>>) {}
// PARTS-NEXT: part stablehlo.reshape (tensor<2x4x4x2xcomplex<f32>>) -> (tensor<8x8xcomplex<f32>>) {}
// PARTS-NEXT: part stablehlo.fft (tensor<8x8xcomplex<f32>>) -> (tensor<8x8xcomplex<f32>>) {fft_length = array<i64: 8, 8>, fft_type = #stablehlo<fft_type FFT>}
// PARTS-NEXT: part stablehlo.reshape (tensor<8x8xcomplex<f32>>) -> (tensor<2x4x4x2xcomplex<f32>>) {}
// PARTS-NEXT: part stablehlo.reshape (tensor<2x4x4x2xcomplex<f32>>) -> (tensor<1x8x8xcomplex<f32>>) {}
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED: %[[OUT:.*]] = stablehlo.reshape {{.*}} -> tensor<1x8x8xcomplex<f32>>
// MUTATED: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<1x8x8xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[OUT]], %[[ONE]]
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @dft_two_transformed_dimensions(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 2 : !a2
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<2><2, 1>
  %pi = axis.product(%fi : !f2)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %al = distributed.LogicalMeshAxes 8 : !a8
  %fl = axis.factor %al : !distributed.logical_mesh_axis<8><8, 1>
  %pl = axis.product(%fl : !f8)
  %am = distributed.LogicalMeshAxes 8 : !a8
  %fm = axis.factor %am : !distributed.logical_mesh_axis<8><8, 1>
  %pm = axis.product(%fm : !f8)
  %x = distributed.Tensor axes(%fi : !f2, %fj : !f8, %fk : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<2>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>, %pl : !axis.factor_group<8>, %pm : !axis.factor_group<8>) roles <([i, j, k])->([i, l, m]) {i=2, j=8, k=8, l=8, m=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2, 4>, array<i64: 4, 2>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 2, 4>, array<i64: 4, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f2, %fl : !f8, %fm : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// The output's local order differs from the input's: only the output side
// transposes, to the output's order.
// PART: error: part 0 differs from the lowering: kernel stablehlo.fft with different shapes
// DROP: error: parts has 1 entries, but lowering emits 2{{$}}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x8xcomplex<f32>>) -> tensor<8x2xcomplex<f32>>
// CHECK: %[[FFT:.*]] = stablehlo.fft %[[ARG]], type = FFT, length = [8]
// CHECK-NEXT: %[[OUT:.*]] = stablehlo.transpose %[[FFT]], dims = [1, 0]
// CHECK-NEXT: return %[[OUT]]
// PARTS-NEXT: part stablehlo.fft (tensor<2x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>) {fft_length = array<i64: 8>, fft_type = #stablehlo<fft_type FFT>}
// PARTS-NEXT: part stablehlo.transpose (tensor<2x8xcomplex<f32>>) -> (tensor<8x2xcomplex<f32>>) {permutation = array<i64: 1, 0>}
// PARTS-NOT: part
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED: %[[OUT:.*]] = stablehlo.transpose
// MUTATED: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<8x2xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[OUT]], %[[ONE]]
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @dft_output_local_order_transposes(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>], local = [array<i64: 1, 0>, array<i64: 0, 1>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
