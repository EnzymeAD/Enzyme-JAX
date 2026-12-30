// RUN: enzymexlamlir-opt --fuse-jit="dag=true top_down=false" %s | FileCheck %s
// RUN: enzymexlamlir-opt --fuse-jit="dag=true top_down=true" %s | FileCheck %s

// A component that cannot fuse as a whole is split at each blocker, and the
// pieces on either side fuse separately.

module {
  llvm.func @k1(%a: !llvm.ptr) {
    llvm.return
  }
  llvm.func @k2(%a: !llvm.ptr, %b: !llvm.ptr) {
    llvm.return
  }
  llvm.func @k3(%a: !llvm.ptr, %b: !llvm.ptr) {
    llvm.return
  }
  llvm.func @k4(%a: !llvm.ptr, %b: !llvm.ptr) {
    llvm.return
  }
  llvm.func @other(%a: !llvm.ptr) {
    llvm.return
  }

  // @k3 reads %n, computed from @k2's result, so it cannot move above @k1.
  func.func @data_blocker(%x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>) -> tensor<4xf32> {
    %a = enzymexla.jit_call @k1 (%x) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %b = enzymexla.jit_call @k2 (%y, %a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %n = stablehlo.negate %b : tensor<4xf32>
    %c = enzymexla.jit_call @k3 (%n, %b) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %d = enzymexla.jit_call @k4 (%z, %c) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %d : tensor<4xf32>
  }

  // The unrelated @other call has effects, so no group may cross it.
  func.func @effect_blocker(%x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>, %w: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %a = enzymexla.jit_call @k1 (%x) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %b = enzymexla.jit_call @k2 (%y, %a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %e = enzymexla.jit_call @other (%w) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %c = enzymexla.jit_call @k3 (%z, %b) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %d = enzymexla.jit_call @k4 (%x, %c) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %d, %e : tensor<4xf32>, tensor<4xf32>
  }
}

// CHECK-LABEL: func.func @data_blocker
// CHECK-NEXT: %[[AB:.*]]:2 = enzymexla.jit_call @fused__k1_k2{{.*}} (
// CHECK-NEXT: %[[N:.*]] = stablehlo.negate %[[AB]]#0
// CHECK-NEXT: %[[CD:.*]]:2 = enzymexla.jit_call @fused__k3_k4{{.*}} (%[[N]], %[[AB]]#0,
// CHECK-NEXT: return %[[CD]]#0

// CHECK-LABEL: func.func @effect_blocker
// CHECK-NEXT: %[[AB:.*]]:2 = enzymexla.jit_call @fused__k1_k2{{.*}} (
// CHECK-NEXT: %[[E:.*]] = enzymexla.jit_call @other
// CHECK-NEXT: %[[CD:.*]]:2 = enzymexla.jit_call @fused__k3_k4{{.*}} (%{{.*}}, %[[AB]]#0,
// CHECK-NEXT: return %[[CD]]#0, %[[E]]
