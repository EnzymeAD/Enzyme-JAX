// A complex scatter-max searched on a 2x2 mesh. Its combiner has a kind but no
// identity on complex numbers, so the sharding rule keeps the edges whole and
// the search never prices a plan reducing over them, which the scatter's base
// case can't lower. The search completes and its winner lowers through the
// whole pipeline.

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-seed=1" --distributed-search-lowering-pipeline %s 2>&1 | FileCheck %s --implicit-check-not=error
// CHECK: "stablehlo.scatter"
// CHECK: stablehlo.maximum

func.func public @main(%table: tensor<64x16xcomplex<f32>>, %ids: tensor<64x1xi32>, %upd: tensor<64x16xcomplex<f32>>) -> tensor<64x16xcomplex<f32>> {
  %s = "stablehlo.scatter"(%table, %ids, %upd) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<complex<f32>>, %b: tensor<complex<f32>>):
    %r = stablehlo.maximum %a, %b : tensor<complex<f32>>
    stablehlo.return %r : tensor<complex<f32>>
  }) : (tensor<64x16xcomplex<f32>>, tensor<64x1xi32>, tensor<64x16xcomplex<f32>>) -> tensor<64x16xcomplex<f32>>
  return %s : tensor<64x16xcomplex<f32>>
}
