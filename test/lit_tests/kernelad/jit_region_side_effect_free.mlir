// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize | FileCheck %s

// The reverse region of a side effect free region is side effect free too, so
// that both can be recorded into a command buffer.

module {
  func.func @main(%arg0: tensor<100xf32>) -> tensor<100xf32> {
    %0 = "enzymexla.jit_region"(%arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], xla_side_effect_free}> ({
    ^bb0(%m: memref<100xf32>):
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c100 = arith.constant 100 : index
      %w0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c100, %c1, %c1) ({
        scf.parallel (%i) = (%c0) to (%c100) step (%c1) {
          %v1 = memref.load %m[%i] : memref<100xf32>
          %v2 = math.exp %v1 : f32
          memref.store %v2, %m[%i] : memref<100xf32>
          scf.reduce
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      "enzymexla.jit_region_yield"() : () -> ()
    }) : (tensor<100xf32>) -> tensor<100xf32>
    return %0 : tensor<100xf32>
  }
}

// CHECK-LABEL: func.func @main
// CHECK:         "enzymexla.jit_region"(%arg0) <{{.*}}xla_side_effect_free}>
// CHECK:         "enzymexla.jit_region"(%{{.+}}) <{{.*}}xla_side_effect_free}>
