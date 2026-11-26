// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;3 binding=0,1 gains=true remove=3@1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OFF_PATH

// off_path: a kernel off the parent's critical path saves nothing. The
// program and plan are print_lns_heuristics.mlir's critical_only case: the
// rollout waits on the first dot's all-reduce, so the second dot (step 1),
// which halves from 4e-06 to 2e-06 ns with axis 3 sharded, is off the
// critical path. Axis 3, its contracting axis, is taken out and is the only
// axis that dot carries alone, so putting it back saves 0, and adds only its
// all-reduce.
// OFF_PATH: remark: gains draft [2:{1}] hints [0] model
// OFF_PATH: 3:2 into 0: gain {{[-0-9.]+}} saved 0 added {{[1-9][0-9.]*}} model
// OFF_PATH-NEXT: 3:2 into new: gain {{[-0-9.]+}} saved 0 added {{[1-9][0-9.]*}} model
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1024x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1024x2xf32>, tensor<2x1024xf32>) -> tensor<1024x1024xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %2 = stablehlo.negate %1 : tensor<1x1xf32>
    return %0, %2 : tensor<1024x1024xf32>, tensor<1x1xf32>
  }
}
