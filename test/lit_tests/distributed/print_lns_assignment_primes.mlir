// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh12 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 6>, !distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>] {axis_bandwidths = [1.0e9, 1.0e11, 1.0e10], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;3:4 unbound-events=true assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRIMES

// assignment_primes: a group of each prime on a mesh of two prime-2 physical
// axes (1 B/ns and 100 B/ns) and a prime-3 one (10 B/ns). The prime-3 group,
// the second dot's contracting axis, is charged on its own prime's one mesh
// digit only: two rounds and 32 KiB, 2 * 1000 + 32768 / 10 = 5276.8. The
// prime-2 group is solved apart and starts on the fast mesh digit 1.
// PRIMES: remark: assignment solved, links differ, first-fit [0 2] binding [1 2]
// PRIMES-NEXT: group 0 2:{1}: [0: 263144 1: 3621.44]
// PRIMES-NEXT: group 1 3:{4}: [2: 5276.8]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2, "z"=3]>
  func.func @main(
      %arg0: tensor<256x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<64x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"z"}]>},
      %arg3: tensor<3x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z"}, {}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<256x2xf32>, tensor<2x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<64x3xf32>, tensor<3x64xf32>) -> tensor<64x64xf32>
    return %0, %1 : tensor<256x256xf32>, tensor<64x64xf32>
  }
}
