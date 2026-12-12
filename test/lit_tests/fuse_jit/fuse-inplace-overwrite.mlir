// RUN: enzymexlamlir-opt --fuse-jit="dag=true" %s | FileCheck %s --check-prefixes=CHECK,DAG
// RUN: enzymexlamlir-opt --fuse-jit="dag=false adjacent=true" %s | FileCheck %s --check-prefixes=CHECK,ADJ

// A call that writes in place into an earlier member's result may only join
// the group if every other user of that result is an earlier member: a fused
// call keeps the two in one buffer, so any later user would see the
// overwritten value.

module {
  llvm.func @f1(!llvm.ptr)
  llvm.func @f2(!llvm.ptr)
  llvm.func @f3(!llvm.ptr, !llvm.ptr)
  llvm.func @k1(%a: !llvm.ptr) attributes {enzymexla.comm} {
    llvm.call @f1(%a) : (!llvm.ptr) -> ()
    llvm.return
  }
  llvm.func @k2(%a: !llvm.ptr) attributes {enzymexla.comm} {
    llvm.call @f2(%a) : (!llvm.ptr) -> ()
    llvm.return
  }
  llvm.func @k3(%a: !llvm.ptr, %b: !llvm.ptr) attributes {enzymexla.comm} {
    llvm.call @f3(%a, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }

  // %a is returned after @k2 overwrites it.
  // CHECK-LABEL: func.func @outside_use
  // CHECK-NEXT: %[[A:.*]] = enzymexla.jit_call @k1
  // CHECK-NEXT: %[[B:.*]] = enzymexla.jit_call @k2 (%[[A]])
  // CHECK-NEXT: return %[[A]], %[[B]]
  func.func @outside_use(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %a = enzymexla.jit_call @k1 (%x) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %b = enzymexla.jit_call @k2 (%a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    return %a, %b : tensor<4xf32>, tensor<4xf32>
  }

  // @k3 reads %a after @k2 overwrites it. Adjacent mode starts a new run at
  // @k2, where %a has its own buffer.
  // CHECK-LABEL: func.func @member_use
  // CHECK-NEXT: %[[A:.*]] = enzymexla.jit_call @k1
  // DAG-NEXT: %[[B:.*]] = enzymexla.jit_call @k2 (%[[A]])
  // DAG-NEXT: %[[C:.*]] = enzymexla.jit_call @k3 (%{{.*}}, %[[A]])
  // DAG-NEXT: return %[[B]], %[[C]]
  // ADJ-NEXT: %[[BC:.*]]:2 = enzymexla.jit_call @fused__k2_k3 (%[[A]], %{{.*}}, %[[A]])
  // ADJ-NEXT: return %[[BC]]#0, %[[BC]]#1
  func.func @member_use(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %a = enzymexla.jit_call @k1 (%x) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %b = enzymexla.jit_call @k2 (%a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %c = enzymexla.jit_call @k3 (%y, %a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %b, %c : tensor<4xf32>, tensor<4xf32>
  }

  // @k2 is the only user of %a, so it may overwrite it in place.
  // CHECK-LABEL: func.func @only_use
  // CHECK-NEXT: %[[AB:.*]] = enzymexla.jit_call @fused__k1_k2 (%{{.*}}) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0
  // CHECK-NEXT: return %[[AB]]
  func.func @only_use(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = enzymexla.jit_call @k1 (%x) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %b = enzymexla.jit_call @k2 (%a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    return %b : tensor<4xf32>
  }

  // @k3 reads %a before @k2 overwrites it.
  // CHECK-LABEL: func.func @earlier_member_use
  // CHECK-NEXT: %[[R:.*]]:2 = enzymexla.jit_call @fused__k1_k3_k2
  // CHECK-NEXT: return
  func.func @earlier_member_use(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %a = enzymexla.jit_call @k1 (%x) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %c = enzymexla.jit_call @k3 (%y, %a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %b = enzymexla.jit_call @k2 (%a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    return %b, %c : tensor<4xf32>, tensor<4xf32>
  }

  // @k3 reads %a through its second operand while writing it through its
  // first.
  // CHECK-LABEL: func.func @same_call_use
  // CHECK-NEXT: %[[A:.*]] = enzymexla.jit_call @k1
  // CHECK-NEXT: %[[C:.*]] = enzymexla.jit_call @k3 (%[[A]], %[[A]])
  // CHECK-NEXT: return %[[C]]
  func.func @same_call_use(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = enzymexla.jit_call @k1 (%x) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>) -> tensor<4xf32>
    %c = enzymexla.jit_call @k3 (%a, %a) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %c : tensor<4xf32>
  }
}
