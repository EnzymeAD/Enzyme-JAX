// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore %s 2>&1 >/dev/null | FileCheck %s

// Explore keys reported by distributed-print-explore, for derivation units and
// for ops carrying a distributed.term_assignment. The report format is
// described in the PrintExplorePass definition in Passes.td.

// A 64-point dft unit. Its contract holds two input digits and no output digit,
// each on its own mesh digit. Both bindings of the two digits to the mesh's
// two axes are classes, since the axes differ in type.
// CHECK: remark: explore key of dft roles {{.*}}{i=64, j=64}
// CHECK-NEXT: mesh digit 0: extent 2 in 0:2@8 out none
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@16 out none
// CHECK-NEXT: legality: admitted
// CHECK-NEXT: samples 2
// CHECK-NEXT: sample 0: axes [0 1]
// CHECK-NEXT: sample 1: axes [1 0]
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft64_finer_contract(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p1, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 32 : <32>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<32><32, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<4>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}


// -----

// A batched dft unit: a 4x8 fft over its last dimension, the batch dimension
// held by mesh digit 1 and an input digit by mesh digit 0. The batch is peeled
// from the key and the mesh digit holding it leaves the sub-problem, so the
// key has one mesh digit.
// CHECK: remark: explore key of dft roles {{.*}}{i=8, j=8}
// CHECK-NEXT: mesh digit 0: extent 2 in 0:2@2 out none
// CHECK-NOT: mesh digit 1
// CHECK: legality: admitted
// CHECK-NEXT: samples 2
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_batch_and_input(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}


// -----

// Two ends that differ only in the names of their mesh digits give one
// canonical key: both ops below hold the same two sub-digit pairs, on swapped
// mesh digits, and report the same digits in the same order.
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK-NEXT: mesh digit 0: extent 2 in 0:2@2 out 1:2@4
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@4 out 1:2@2
// CHECK-NEXT: legality: admitted
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK-NEXT: mesh digit 0: extent 2 in 0:2@2 out 1:2@4
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@4 out 1:2@2
// CHECK-NEXT: legality: admitted
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
// Mesh digit 1 holds input 0:2@4 and output 1:2@2; mesh digit 0 holds the rest.
func.func @names_first(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64: 0, 2>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
// The same ends with the mesh digits' names swapped.
func.func @names_swapped(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64: 0, 2>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64: 0, 1>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A legal end pair on a 16-point dft: mesh digit 1 holds the input digit
// 0:2@4 and the output digit 1:2@2, which a derivation can keep together.
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK-NEXT: mesh digit 0: extent 2 in none out none
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@4 out 1:2@2
// CHECK-NEXT: legality: admitted
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @legal(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// Illegal end pairs on a 16-point dft, which no derivation admits:
// - the major output digit 1:2@8 on its own;
// - the major input digit 0:2@8 on its own;
// - both major digits on one mesh digit.
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: mesh digit 1: extent 2 in none out 1:2@8
// CHECK-NEXT: legality: not admitted
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: mesh digit 1: extent 2 in 0:2@8 out none
// CHECK-NEXT: legality: not admitted
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: mesh digit 1: extent 2 in 0:2@8 out 1:2@8
// CHECK-NEXT: legality: not admitted
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
// The major output digit on its own.
func.func @illegal_output(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 0>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
// The major input digit on its own.
func.func @illegal_input(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 0>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
// The major digit of both sides on one mesh digit.
func.func @illegal_pair(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 0>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 0>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// Co-axial bindings are sampled. Three mesh digits of extent 2 with distinct
// ends go to a mesh of an axis of extent 4 and one of extent 2, so exactly one
// of them is on the small axis and the other two share the big one.
// CHECK: remark: explore key of dft roles {{.*}}{i=64, j=64}
// CHECK: samples 3
// CHECK-DAG: axes [0 0 1]
// CHECK-DAG: axes [0 1 0]
// CHECK-DAG: axes [1 0 0]
!big = !distributed.physical_comm_axis<4, 2>
!small = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mixed device_target "cpu" axes [!big, !small]
func.func @coaxial(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] {distributed.term_assignment = {mesh = @mixed, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64: 0, 3>, array<i64: 0, 4>, array<i64: 0, 5>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64>, array<i64>, array<i64>]}]}} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// At most eight bindings are returned: four mesh digits with distinct ends on a
// mesh of four axes of different types have 24 classes.
// CHECK: remark: explore key of dft roles {{.*}}{i=256, j=256}
// CHECK: samples 8
// CHECK-NEXT: sample 0: axes [
// CHECK: sample 7: axes [
// CHECK-NOT: sample 8
!a0 = !distributed.physical_comm_axis<2, 8>
!a1 = !distributed.physical_comm_axis<2, 4>
!a2 = !distributed.physical_comm_axis<2, 2>
!a3 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @four device_target "cpu" axes [!a0, !a1, !a2, !a3]
func.func @capped(%a: tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [256] {distributed.term_assignment = {mesh = @four, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>, array<i64: 2, 1, 2>, array<i64: 3, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64: 0, 2>, array<i64: 0, 3>, array<i64: 0, 4>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2, 2, 2>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}} : (tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>>
  return %0 : tensor<256xcomplex<f32>>
}

// -----

// Physical axes of one type are interchangeable, so mesh digits that agree in
// their ends are one class however they are spread over them: the two idle
// digits and the digit holding an input digit have exactly one binding class on
// two axes of extent 4.
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: samples 1
// CHECK-NOT: sample 1
!a = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @twin device_target "cpu" axes [!a, !a]
func.func @same_type_axes(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @twin, digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64>, array<i64>, array<i64: 0, 3>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64>, array<i64>, array<i64>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
