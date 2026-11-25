// The winner's derivation units manifest under their fixed plans: the 64-point
// fft unit (print_plan_digits_unit_slot_conflicts' input) searched by the large
// neighbourhood search, then lowered in the numerics harness's order, and both
// verify.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns search-rollouts=20" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline %s | FileCheck %s --check-prefix=UNIT
// UNIT: "distributed.DistributedFunction"
// UNIT: stablehlo.fft

// A unit's cached part agrees with a fresh read.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns search-rollouts=20 log-progress=true part-cache=check" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNIT_CACHE_CHECK
// UNIT_CACHE_CHECK: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
