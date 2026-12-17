// RUN: enzymexlamlir-opt --canonicalize --fuse-jit %s | FileCheck %s

// Verify ReadNoneArg and ReadOnlyArg keep `sdy.sharding_rule` in sync when
// dropping unused operands or readonly aliased results, and that `fuse-jit`
// does not fuse calls carrying `sdy.sharding_rule`.

llvm.func @copy_fn(%in: !llvm.ptr {llvm.readonly}, %dead: !llvm.ptr {llvm.readnone}, %out: !llvm.ptr {llvm.writeonly}) {
  %v = llvm.load %in : !llvm.ptr -> f64
  llvm.store %v, %out : f64, !llvm.ptr
  llvm.return
}

// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[A:.+]]: tensor<8x5xf64>, %[[DEAD:.+]]: tensor<8x3xf64>, %[[OUT:.+]]: tensor<8x5xf64>)
// CHECK-NEXT: %[[R0:.+]] = enzymexla.jit_call @copy_fn (%[[A]], %[[OUT]])
// CHECK-SAME: output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]
// CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k])->([i, l]) {i=8, j=5, k=5, l=5} need_replication={j, k, l}, custom>
// CHECK-SAME: : (tensor<8x5xf64>, tensor<8x5xf64>) -> tensor<8x5xf64>
// CHECK-NEXT: %[[R1:.+]] = enzymexla.jit_call @copy_fn (%[[R0]], %[[OUT]])
// CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k])->([i, l]) {i=8, j=5, k=5, l=5} need_replication={j, k, l}, custom>
// CHECK-NEXT: return %[[A]], %[[R1]]
func.func @main(%a: tensor<8x5xf64>, %dead: tensor<8x3xf64>, %out: tensor<8x5xf64>) -> (tensor<8x5xf64>, tensor<8x5xf64>) {
  %r0:2 = enzymexla.jit_call @copy_fn (%a, %dead, %out) <
      output_operand_aliases = [
        #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>,
        #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 2, operand_tuple_indices = []>
      ], xla_side_effect_free> {
      sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k], [i, l])->([i, m], [i, n]) {i=8, j=5, k=3, l=5, m=5, n=5} need_replication={j, k, l, m, n}, custom>
    } : (tensor<8x5xf64>, tensor<8x3xf64>, tensor<8x5xf64>) -> (tensor<8x5xf64>, tensor<8x5xf64>)
  %r1:2 = enzymexla.jit_call @copy_fn (%r0#1, %dead, %out) <
      output_operand_aliases = [
        #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>,
        #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 2, operand_tuple_indices = []>
      ], xla_side_effect_free> {
      sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, k], [i, l])->([i, m], [i, n]) {i=8, j=5, k=3, l=5, m=5, n=5} need_replication={j, k, l, m, n}, custom>
    } : (tensor<8x5xf64>, tensor<8x3xf64>, tensor<8x5xf64>) -> (tensor<8x5xf64>, tensor<8x5xf64>)
  return %r0#0, %r1#1 : tensor<8x5xf64>, tensor<8x5xf64>
}
