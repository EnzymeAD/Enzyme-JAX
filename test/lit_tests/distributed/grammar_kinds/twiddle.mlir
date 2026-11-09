// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=check-parts %s -o /dev/null 2>&1 | count 0
// RUN: not enzymexlamlir-opt --verify-each --split-input-file "--distributed-lower-grammar-term=check-parts mutate=part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART
// RUN: not enzymexlamlir-opt --verify-each --split-input-file "--distributed-lower-grammar-term=check-parts mutate=drop-part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DROP
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=mutate=lowering %s | FileCheck %s --check-prefix=MUTATED

// The base case of the twiddle kind multiplies each element by w^(a*b), where a
// and b are the element's global indices along dimensions 0 and 1 and
// w = exp(-2*pi*i/N) with N the product of the two extents. Each index is built
// from this device's coordinates (held digits) and the element's position
// (local digits).
//
// Each case is checked for the lowered program and for the parts the kind
// reports. check-parts requires the two to agree, and mutate=part and
// mutate=drop-part show that it notices when they don't, once per case: PART
// expects each case's altered first part, DROP each case's part count.
// mutate=lowering adds a complex one to each case's lowered output (MUTATED).
// The first part of every case is a constant, and the number of parts is
// incidental, so only that the counts differ by one is checked.

// Dimension 0 holds its major digit and dimension 1 is local: a's held digit
// comes from the device's coordinate, b is read off the position. N = 4 * 8 = 32,
// so the forward angle step is -2*pi/32.
// PART: error: part 0 differs from the lowering: kernel stablehlo.constant with different shapes
// DROP: error: parts has {{[0-9]+}} entries, but lowering emits {{[0-9]+}}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x8xcomplex<f32>>)
// CHECK: %[[ID:.*]] = stablehlo.partition_id
// CHECK: %[[DEVICE:.*]] = stablehlo.convert %[[ID]]
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder
// CHECK: stablehlo.multiply %[[COORDINATE]]
// CHECK: stablehlo.iota dim = 0 : tensor<2x8xi64>
// CHECK: stablehlo.iota dim = 1 : tensor<2x8xi64>
// CHECK: stablehlo.add {{.*}} : tensor<2x8xi64>
// CHECK-NEXT: %[[PRODUCT:.*]] = stablehlo.multiply {{.*}} : tensor<2x8xi64>
// CHECK-NEXT: %[[REAL:.*]] = stablehlo.convert %[[PRODUCT]] : {{.*}} -> tensor<2x8xf32>
// CHECK-NEXT: %[[STEP:.*]] = stablehlo.constant dense<-0.1963495{{.*}}> : tensor<2x8xf32>
// CHECK-NEXT: %[[ANGLE:.*]] = stablehlo.multiply %[[REAL]], %[[STEP]]
// CHECK-NEXT: %[[COSINE:.*]] = stablehlo.cosine %[[ANGLE]]
// CHECK-NEXT: %[[SINE:.*]] = stablehlo.sine %[[ANGLE]]
// CHECK-NEXT: %[[FACTOR:.*]] = stablehlo.complex %[[COSINE]], %[[SINE]] : tensor<2x8xcomplex<f32>>
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.multiply %[[ARG]], %[[FACTOR]]
// CHECK-NEXT: return %[[RESULT]]
// PARTS: part stablehlo.iota () -> (tensor<2x8xi64>) {iota_dimension = 0 : i64}
// PARTS: part stablehlo.iota () -> (tensor<2x8xi64>) {iota_dimension = 1 : i64}
// PARTS: part stablehlo.convert (tensor<2x8xi64>) -> (tensor<2x8xf32>) {}
// PARTS-NEXT: part stablehlo.constant () -> (tensor<2x8xf32>) {value = dense<-0.1963495{{.*}}> : tensor<2x8xf32>}
// PARTS-NEXT: part stablehlo.multiply (tensor<2x8xf32>, tensor<2x8xf32>) -> (tensor<2x8xf32>) {}
// PARTS-NEXT: part stablehlo.cosine (tensor<2x8xf32>) -> (tensor<2x8xf32>) {}
// PARTS-NEXT: part stablehlo.sine (tensor<2x8xf32>) -> (tensor<2x8xf32>) {}
// PARTS-NEXT: part stablehlo.complex (tensor<2x8xf32>, tensor<2x8xf32>) -> (tensor<2x8xcomplex<f32>>) {}
// PARTS-NEXT: part stablehlo.multiply (tensor<2x8xcomplex<f32>>, tensor<2x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>) {}
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED: %[[RESULT:.*]] = stablehlo.multiply {{.*}} : tensor<2x8xcomplex<f32>>
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<2x8xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[RESULT]], %[[ONE]]
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @twiddle_forward_held_major_digit(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=4, j=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// The inverse twiddle conjugates: the angle step has the opposite sign.
// PART: error: part 0 differs from the lowering: kernel stablehlo.constant with different shapes
// DROP: error: parts has {{[0-9]+}} entries, but lowering emits {{[0-9]+}}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x8xcomplex<f32>>)
// CHECK: %[[STEP:.*]] = stablehlo.constant dense<0.1963495{{.*}}> : tensor<2x8xf32>
// CHECK-NEXT: %[[ANGLE:.*]] = stablehlo.multiply {{.*}}, %[[STEP]]
// CHECK-NEXT: %[[COSINE:.*]] = stablehlo.cosine %[[ANGLE]]
// CHECK-NEXT: %[[SINE:.*]] = stablehlo.sine %[[ANGLE]]
// CHECK-NEXT: %[[FACTOR:.*]] = stablehlo.complex %[[COSINE]], %[[SINE]]
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.multiply %[[ARG]], %[[FACTOR]]
// CHECK-NEXT: return %[[RESULT]]
// PARTS: part stablehlo.constant () -> (tensor<2x8xf32>) {value = dense<0.1963495{{.*}}> : tensor<2x8xf32>}
// PARTS-NEXT: part stablehlo.multiply (tensor<2x8xf32>, tensor<2x8xf32>) -> (tensor<2x8xf32>) {}
// PARTS-NEXT: part stablehlo.cosine (tensor<2x8xf32>) -> (tensor<2x8xf32>) {}
// PARTS-NEXT: part stablehlo.sine (tensor<2x8xf32>) -> (tensor<2x8xf32>) {}
// PARTS-NEXT: part stablehlo.complex (tensor<2x8xf32>, tensor<2x8xf32>) -> (tensor<2x8xcomplex<f32>>) {}
// PARTS-NEXT: part stablehlo.multiply (tensor<2x8xcomplex<f32>>, tensor<2x8xcomplex<f32>>) -> (tensor<2x8xcomplex<f32>>) {}
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED: %[[RESULT:.*]] = stablehlo.multiply {{.*}} : tensor<2x8xcomplex<f32>>
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<2x8xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[RESULT]], %[[ONE]]
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @twiddle_inverse(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=4, j=8}> params {inverse = true} {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A local dimension mixes digits of both dimensions: a is read off positions
// along both local dimensions, and so is b.
// PART: error: part 0 differs from the lowering: kernel stablehlo.constant with different shapes
// DROP: error: parts has {{[0-9]+}} entries, but lowering emits {{[0-9]+}}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<4x2xcomplex<f32>>)
// CHECK: stablehlo.iota dim = 0 : tensor<4x2xi64>
// CHECK: stablehlo.iota dim = 1 : tensor<4x2xi64>
// CHECK: stablehlo.iota dim = 0 : tensor<4x2xi64>
// CHECK: %[[FACTOR:.*]] = stablehlo.complex {{.*}} : tensor<4x2xcomplex<f32>>
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.multiply %[[ARG]], %[[FACTOR]]
// CHECK-NEXT: return %[[RESULT]]
// PARTS: part stablehlo.iota () -> (tensor<4x2xi64>) {iota_dimension = 0 : i64}
// PARTS: part stablehlo.iota () -> (tensor<4x2xi64>) {iota_dimension = 1 : i64}
// PARTS: part stablehlo.convert (tensor<4x2xi64>) -> (tensor<4x2xf32>) {}
// PARTS-NEXT: part stablehlo.constant () -> (tensor<4x2xf32>) {value = dense<-0.1963495{{.*}}> : tensor<4x2xf32>}
// PARTS-NEXT: part stablehlo.multiply (tensor<4x2xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>) {}
// PARTS-NEXT: part stablehlo.cosine (tensor<4x2xf32>) -> (tensor<4x2xf32>) {}
// PARTS-NEXT: part stablehlo.sine (tensor<4x2xf32>) -> (tensor<4x2xf32>) {}
// PARTS-NEXT: part stablehlo.complex (tensor<4x2xf32>, tensor<4x2xf32>) -> (tensor<4x2xcomplex<f32>>) {}
// PARTS-NEXT: part stablehlo.multiply (tensor<4x2xcomplex<f32>>, tensor<4x2xcomplex<f32>>) -> (tensor<4x2xcomplex<f32>>) {}
// PARTS-NOT: part
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED: %[[RESULT:.*]] = stablehlo.multiply {{.*}} : tensor<4x2xcomplex<f32>>
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<4x2xcomplex<f32>>
// MUTATED-NEXT: stablehlo.add %[[RESULT]], %[[ONE]]
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @twiddle_mixed_local_dimensions(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 8 : !a8
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<8><8, 1>
  %pi = axis.product(%fi : !f8)
  %aj = distributed.LogicalMeshAxes 4 : !a4
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<4><4, 1>
  %pj = axis.product(%fj : !f4)
  %x = distributed.Tensor axes(%fi : !f8, %fj : !f4) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%pi : !axis.factor_group<8>, %pj : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 1>, array<i64: 1, 0>], local = [array<i64: 1, 1, 0, 2>, array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 2, 2>], layout = [array<i64: 0, 1>, array<i64: 1, 0>], local = [array<i64: 1, 1, 0, 2>, array<i64: 0, 0>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f8, %fj : !f4) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
