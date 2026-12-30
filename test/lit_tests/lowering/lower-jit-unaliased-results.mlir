// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(lower-jit{jit=false})" --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(lower-jit{dump_final_module=true})" --split-input-file -o /dev/null 2>&1 | FileCheck %s --check-prefix=ENTRY

// The entry point is given the buffers of the operands, then of all the
// results. The buffers of @scale are operand 0, operand 1 and result 1.

llvm.func @scale(%in: !llvm.ptr, %inout: !llvm.ptr, %out: !llvm.ptr) {
  %a = llvm.load %in : !llvm.ptr -> f32
  %b = llvm.load %inout : !llvm.ptr -> f32
  %c = llvm.fmul %a, %b : f32
  llvm.store %c, %inout : f32, !llvm.ptr
  llvm.store %a, %out : f32, !llvm.ptr
  llvm.return
}

func.func @main(%a: tensor<f32>, %b: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
  %r:2 = enzymexla.jit_call @scale (%a, %b) <{
    output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 1, operand_tuple_indices = []>]
  }> : (tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)
  return %r#0, %r#1 : tensor<f32>, tensor<f32>
}

// CHECK-LABEL: func.func @main
// CHECK: %[[R:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%arg0, %arg1)
// CHECK-SAME: output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 1, operand_tuple_indices = []>]
// CHECK-SAME: : (tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)
// CHECK: return %[[R]]#0, %[[R]]#1

// ENTRY-LABEL: define void @entry(ptr %0)
// ENTRY: getelementptr inbounds i8, ptr %0, i64 0{{$}}
// ENTRY: getelementptr inbounds i8, ptr %0, i64 8{{$}}
// ENTRY: getelementptr inbounds i8, ptr %0, i64 24{{$}}

// -----

// The same function called with different aliases gets different entry points.

llvm.func @copy(%a: !llvm.ptr, %b: !llvm.ptr) {
  %v = llvm.load %a : !llvm.ptr -> f32
  llvm.store %v, %b : f32, !llvm.ptr
  llvm.return
}

func.func @two_entries(%a: tensor<f32>, %b: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
  %0 = enzymexla.jit_call @copy (%a, %b) <{
    output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]
  }> : (tensor<f32>, tensor<f32>) -> tensor<f32>
  %1:2 = enzymexla.jit_call @copy (%a) <{
    output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>]
  }> : (tensor<f32>) -> (tensor<f32>, tensor<f32>)
  return %0, %1#1 : tensor<f32>, tensor<f32>
}

// CHECK-LABEL: func.func @two_entries
// CHECK: stablehlo.custom_call @enzymexla_compile_cpu(%arg0, %arg1)
// CHECK: stablehlo.custom_call @enzymexla_compile_cpu(%arg0)

// ENTRY-LABEL: define void @entry(ptr %0)
// ENTRY: getelementptr inbounds i8, ptr %0, i64 0{{$}}
// ENTRY: getelementptr inbounds i8, ptr %0, i64 8{{$}}
// ENTRY-LABEL: define void @entry(ptr %0)
// ENTRY: getelementptr inbounds i8, ptr %0, i64 0{{$}}
// ENTRY: getelementptr inbounds i8, ptr %0, i64 16{{$}}

// -----

// The ordering token is an operand and a result of the custom call without
// being passed to @fill, whose only buffer is that of result 0.

llvm.func @fill(%out: !llvm.ptr) {
  %v = llvm.mlir.constant(1.0 : f32) : f32
  llvm.store %v, %out : f32, !llvm.ptr
  llvm.return
}

func.func @ordered() -> tensor<2x3xf32> {
  %0 = enzymexla.jit_call @fill () <{
    operand_layouts = [], result_layouts = [dense<[0, 1]> : tensor<2xindex>]
  }> {enzymexla.require_jit_ordering} : () -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @ordered
// CHECK: %[[TOKEN:.+]] = stablehlo.{{after_all|create_token}}
// CHECK: %[[R:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%[[TOKEN]])
// CHECK-SAME: output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 0, operand_tuple_indices = []>]
// CHECK-SAME: result_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<> : tensor<0xindex>]
// CHECK-SAME: : (!stablehlo.token) -> (tensor<2x3xf32>, !stablehlo.token)
// CHECK: return %[[R]]#0

// ENTRY-LABEL: define void @entry(ptr %0)
// ENTRY: getelementptr inbounds i8, ptr %0, i64 8{{$}}
