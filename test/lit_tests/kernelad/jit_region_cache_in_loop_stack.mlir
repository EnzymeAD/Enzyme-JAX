// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --cse | FileCheck %s

// The buffers cached by a jit_region in a loop start out as the slices of the
// loop stacks they are written back to, not as a shared constant.

module {
  func.func @main(%arg0: tensor<50xf32>) -> tensor<50xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c3 = stablehlo.constant dense<3> : tensor<i64>
    %r:2 = stablehlo.while(%iv = %c0, %x = %arg0) : tensor<i64>, tensor<50xf32>
    cond {
      %cmp = stablehlo.compare LT, %iv, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cmp : tensor<i1>
    } do {
      %0 = "enzymexla.jit_region"(%x) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> ({
      ^bb0(%m: memref<50xf32>):
        %i0 = arith.constant 0 : index
        %i1 = arith.constant 1 : index
        %i50 = arith.constant 50 : index
        %w0 = "enzymexla.gpu_wrapper"(%i1, %i1, %i1, %i50, %i1, %i1) ({
          scf.parallel (%i) = (%i0) to (%i50) step (%i1) {
            %v1 = memref.load %m[%i] : memref<50xf32>
            %v2 = math.exp %v1 : f32
            memref.store %v2, %m[%i] : memref<50xf32>
            scf.reduce
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %w1 = "enzymexla.gpu_wrapper"(%i1, %i1, %i1, %i50, %i1, %i1) ({
          scf.parallel (%i) = (%i0) to (%i50) step (%i1) {
            %v1 = memref.load %m[%i] : memref<50xf32>
            %v2 = math.exp %v1 : f32
            memref.store %v2, %m[%i] : memref<50xf32>
            scf.reduce
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        "enzymexla.jit_region_yield"() : () -> ()
      }) : (tensor<50xf32>) -> tensor<50xf32>
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      stablehlo.return %next, %0 : tensor<i64>, tensor<50xf32>
    }
    return %r#1 : tensor<50xf32>
  }
}

// CHECK-LABEL: func.func @main
// CHECK:         stablehlo.while(%[[IV:.+]] = %{{.+}}, %[[X:.+]] = %arg0, %[[STACK0:.+]] = %{{.+}}, %[[STACK1:.+]] = %{{.+}})
// CHECK:         } do {
// CHECK-NEXT:      %[[SLICE0:.+]] = stablehlo.dynamic_slice %[[STACK0]], %[[IV]], %[[C0:.+]], sizes = [1, 50]
// CHECK-NEXT:      %[[INIT0:.+]] = stablehlo.reshape %[[SLICE0]] : (tensor<1x50xf32>) -> tensor<50xf32>
// CHECK-NEXT:      %[[SLICE1:.+]] = stablehlo.dynamic_slice %[[STACK1]], %[[IV]], %[[C0]], sizes = [1, 50]
// CHECK-NEXT:      %[[INIT1:.+]] = stablehlo.reshape %[[SLICE1]] : (tensor<1x50xf32>) -> tensor<50xf32>
// CHECK-NEXT:      %[[R:.+]]:3 = "enzymexla.jit_region"(%[[X]], %[[INIT0]], %[[INIT1]])
// CHECK-NOT:       enzymexla.uninitialized
// CHECK:           %[[UPDATE1:.+]] = stablehlo.reshape %[[R]]#2
// CHECK-NEXT:      %[[NEXT1:.+]] = stablehlo.dynamic_update_slice %[[STACK1]], %[[UPDATE1]], %[[IV]], %[[C0]]
// CHECK-NEXT:      %[[UPDATE0:.+]] = stablehlo.reshape %[[R]]#1
// CHECK-NEXT:      %[[NEXT0:.+]] = stablehlo.dynamic_update_slice %[[STACK0]], %[[UPDATE0]], %[[IV]], %[[C0]]
// CHECK:           stablehlo.return %{{.+}}, %[[R]]#0, %[[NEXT0]], %[[NEXT1]]
