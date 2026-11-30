// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline="dump-value-axes=true whole-program=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DUMP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-rollouts=20 search-seed=0" --distributed-search-lowering-pipeline %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// A batched eigensolver, as JAX emits it for the CPU, solves each 64x64 matrix
// whole. Its Shardy rule calls every dimension pass-through, but only the
// batch dimension is shardable, so whatever plan the search picks, the
// per-device call keeps whole matrices.

// DUMP: ===== Logical Axes per Value =====
// DUMP-NEXT: %arg0 : [%[[BATCH:[0-9]+]]] [%{{[0-9]+}}] [%{{[0-9]+}}]
// DUMP-NEXT: %{{[0-9]+}}#0 : [%[[BATCH]]] [%{{[0-9]+}}(unshardable)] [%{{[0-9]+}}(unshardable)]
// DUMP-NEXT: %{{[0-9]+}}#1 : [%[[BATCH]]] [%{{[0-9]+}}(unshardable)]
// DUMP-NEXT: %{{[0-9]+}}#2 : [%[[BATCH]]]
// DUMP: ===== End Logical Axes per Value =====

// LOWER-NOT: custom_call @lapack_ssyevd_ffi
// LOWER: stablehlo.custom_call @lapack_ssyevd_ffi({{.*}}) {{.*}}: (tensor<{{[0-9]+}}x64x64xf32>) -> (tensor<{{[0-9]+}}x64x64xf32>, tensor<{{[0-9]+}}x64xf32>, tensor<{{[0-9]+}}xi32>)
// LOWER-NOT: custom_call @lapack_ssyevd_ffi
func.func public @main(%a: tensor<8x64x64xf32>) -> (tensor<8x64x64xf32>, tensor<8x64xf32>, tensor<8xi32>) {
  %0:3 = stablehlo.custom_call @lapack_ssyevd_ffi(%a) {mhlo.backend_config = {mode = 86 : ui8, uplo = 76 : ui8}, mhlo.frontend_attributes = {num_batch_dims = "1"}, operand_layouts = [dense<[1, 2, 0]> : tensor<3xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<[1, 2, 0]> : tensor<3xindex>, dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>], sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, m], [i, n], [i]) {i=8, j=64, k=64, l=64, m=64, n=64}, custom>} : (tensor<8x64x64xf32>) -> (tensor<8x64x64xf32>, tensor<8x64xf32>, tensor<8xi32>)
  return %0#0, %0#1, %0#2 : tensor<8x64x64xf32>, tensor<8x64xf32>, tensor<8xi32>
}
