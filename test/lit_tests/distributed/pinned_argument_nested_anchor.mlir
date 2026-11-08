// RUN: enzymexlamlir-opt --convert-main-to-distributed-function=dump-value-axes %s 2>&1 | FileCheck %s

// An anchor in a nested region does not pin the argument it uses: only the
// argument's own block's axis metadata reaches module scope, so the argument
// keeps a free symbol and the function converts.
// CHECK: ===== Logical Axes per Value =====
// CHECK-NEXT: %arg0 : [a{{[0-9]+}}]{{$}}
// CHECK: "distributed.DistributedFunction"
module {
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %r = scf.execute_region -> tensor<4xf32> {
      %lm = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
      %f = axis.factor %lm : !distributed.logical_mesh_axis<4><4, 1>
      %g = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
      %anchored = distributed.AnchorPartitioning %x axes (%g : !axis.factor_group<4>) : tensor<4xf32>
      scf.yield %anchored : tensor<4xf32>
    }
    %e = stablehlo.exponential %r : tensor<4xf32>
    return %e : tensor<4xf32>
  }
}
