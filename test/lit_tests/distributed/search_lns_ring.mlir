// The search on a ring of 4, whose two digits it keeps apart: every atom key
// it merges and every part it caches must price as a fresh positional read
// (atom-key=check, part-cache=check), else the search fails. Only that it
// completes is checked; the winner is not.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"ring\"]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="unit-plans=sparse atom-key=check part-cache=check search-rollouts=20 log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s
// CHECK: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
