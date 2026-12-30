// RUN: enzymexlamlir-opt %s --canonicalize --split-input-file | FileCheck %s --check-prefix=CANON
// RUN: enzymexlamlir-opt %s --jit-region-to-jit-call --split-input-file | FileCheck %s --check-prefix=CALL
// RUN: enzymexlamlir-opt %s --jit-region-to-jit-call --jit-call-to-jit-region --split-input-file | FileCheck %s --check-prefix=REGION

// The input %b is unused and the buffer of %a is readonly: the input %b is
// erased and the result read from %a is replaced by it.
func.func @main(%a: tensor<2x3xf32>, %b: tensor<f32>) -> (tensor<2x3xf32>, tensor<3x2xf32>) {
  %r:2 = "enzymexla.jit_region"(%a, %b) <{
    arg_attrs = [{llvm.readonly}, {}, {llvm.noalias}],
    operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>],
    result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[0, 1]> : tensor<2xindex>],
    result_attrs = [{enzymexla.tag = 0 : i64}, {enzymexla.tag = 1 : i64}],
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%ma: memref<2x3xf32>, %mb: memref<f32>, %mr: memref<3x2xf32>):
    %c0 = arith.constant 0 : index
    %v = memref.load %ma[%c0, %c0] : memref<2x3xf32>
    memref.store %v, %mr[%c0, %c0] : memref<3x2xf32>
    enzymexla.jit_region_yield
  }) : (tensor<2x3xf32>, tensor<f32>) -> (tensor<2x3xf32>, tensor<3x2xf32>)
  return %r#0, %r#1 : tensor<2x3xf32>, tensor<3x2xf32>
}

// CANON-LABEL: func.func @main
// CANON-SAME: (%[[A:.+]]: tensor<2x3xf32>, %{{.+}}: tensor<f32>)
// CANON: %[[R:.+]] = "enzymexla.jit_region"(%[[A]])
// CANON-SAME: arg_attrs = [{llvm.readonly}, {llvm.noalias}]
// CANON-SAME: operand_layouts = [dense<[1, 0]> : tensor<2xindex>]
// CANON-SAME: output_operand_aliases = []
// CANON-SAME: result_attrs = [{enzymexla.tag = 1 : i64}]
// CANON-SAME: result_layouts = [dense<[0, 1]> : tensor<2xindex>]
// CANON-NEXT: ^bb0(%{{.+}}: memref<2x3xf32>, %{{.+}}: memref<3x2xf32>):
// CANON: return %[[A]], %[[R]]

// CALL-LABEL: func.func @main
// CALL: enzymexla.jit_call @main_jit_region (%arg0, %arg1)
// CALL-SAME: result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[0, 1]> : tensor<2xindex>]
// CALL-SAME: : (tensor<2x3xf32>, tensor<f32>) -> (tensor<2x3xf32>, tensor<3x2xf32>)
// CALL: func.func private @main_jit_region(%{{.+}}: memref<2x3xf32> {llvm.readonly}, %{{.+}}: memref<f32>, %{{.+}}: memref<3x2xf32> {llvm.noalias})

// REGION-LABEL: func.func @main
// REGION: "enzymexla.jit_region"(%arg0, %arg1)
// REGION-SAME: arg_attrs = [{llvm.readonly}, {}, {llvm.noalias}]
// REGION-SAME: result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[0, 1]> : tensor<2xindex>]
// REGION-NEXT: ^bb0(%{{.+}}: memref<2x3xf32>, %{{.+}}: memref<f32>, %{{.+}}: memref<3x2xf32>):
// REGION-NOT: @main_jit_region
