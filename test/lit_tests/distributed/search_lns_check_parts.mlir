// check-parts compares each checked plan's parts with its IR and remarks the
// sums of its lowering. The input is a batched 8-point fft on a 2x2 mesh with
// different link speeds per axis (as in search_lns_sparse.mlir), so every plan
// holds a derivation unit.

// check-parts=all checks every plan, comparing each unit term by term with its fixed plan.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="check-parts=all search-rollouts=20 search-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS --implicit-check-not=mismatch --implicit-check-not=error
// PARTS: remark: distributed-search-strategies: check-parts lowered sums for search candidate uid={{[0-9]+}}

// Plans whose binding the walk moves off first-fit are checked at the walked record binding.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="check-parts=all binding-start=first-fit search-rollouts=20 search-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS --implicit-check-not=mismatch --implicit-check-not=error

// unit-plans=sparse compares each unit with the plan the search priced, manifested at the search's own unit-budget-doublings.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="unit-plans=sparse unit-budget-doublings=2 check-parts=all search-rollouts=20 search-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS --implicit-check-not=mismatch --implicit-check-not=error

// count: check-parts=1 checks the first feasible plan only.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="check-parts=1 search-rollouts=20 search-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE --implicit-check-not=mismatch --implicit-check-not=error
// ONE: check-parts lowered sums for search candidate
// ONE-NOT: check-parts lowered sums

func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
