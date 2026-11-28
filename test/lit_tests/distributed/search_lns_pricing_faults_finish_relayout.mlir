// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 unit-estimates=none" --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-relayout-key=check force-pricing-fault=relayout-key@finish unit-estimates=none" %s -o /dev/null 2>&1 | FileCheck %s

// A path-relayout-key=check difference met in the finishing solves of a
// second search, although the first priced the same relayouts. Both searches
// go without gain estimates, whose charge store would otherwise meet the
// finishing solves' relayouts first, as their patterns' representatives,
// which are never compared. The forced fault fires only if a finishing solve
// prices an input relayout. No input was found that forces one in every
// plan, so the case depends on the search reaching one, as the finishing
// solves of this 2 x 8 fft do on this mesh.
// CHECK: error: distributed-search-strategies: the pricing is at fault (noticed after a finishing re-price): relayout-key=check:

module {
func.func @main(%a: tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
  return %0 : tensor<2x8xcomplex<f32>>
}
}
