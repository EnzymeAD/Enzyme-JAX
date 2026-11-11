// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-explore="unit-query=true" %s

// A unit query fails loudly on a contract that no derivation admits: the
// search builds only legal contracts, so there is no fallback.

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @inadmissible_ends(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  // expected-error@+1 {{unit query: no derivation admits the ends of dft roles}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 2>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64: 0, 0>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
// An op that is not of a grammar kind is not a unit.
func.func @negative_not_a_unit(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{unit-query needs an op of a grammar kind}}
  %0 = stablehlo.negate %a {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}} : tensor<8xf32>
  return %0 : tensor<8xf32>
}
