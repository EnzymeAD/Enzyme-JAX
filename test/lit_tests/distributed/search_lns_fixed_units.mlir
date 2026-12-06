// A batched 8-point fft, a derivation unit, searched under its fixed plan:
// Main/info.json has no unit counters and no winner units, and the unit's
// part names its source and no plan text. Chunking is off, as its stall
// counters have a units key of their own.
// RUN: rm -rf %t.fixed && mkdir -p %t.fixed
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.fixed module-name=fixed" --verify-each --distributed-search-strategies="chunks=off unit-plans=fixed part-cache=check search-rollouts=20" %s -o /dev/null
// RUN: cat %t.fixed/fixed-*/Main/info.json | FileCheck %s --check-prefix=FIXED
// RUN: cat %t.fixed/fixed-*/Candidates/1/parts.json | FileCheck %s --check-prefix=FIXED_PARTS
// FIXED: "lns":{
// FIXED-NOT: "units"
// FIXED-NOT: "winner_units"
// FIXED_PARTS: "kind":"unit"
// FIXED_PARTS-SAME: "source":"fixed"
// FIXED_PARTS-NOT: "plan"

func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
