// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

llvm.func @callee(!llvm.ptr, !llvm.ptr)

func.func @valid(%a: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %0 = enzymexla.jit_call @callee (%a) : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %1 = enzymexla.jit_call @callee (%a) <{operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]}> : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %1 : tensor<3x2xf32>
}

// -----

llvm.func @callee(!llvm.ptr, !llvm.ptr)

func.func @missing_result_layouts(%a: tensor<4xf32>) {
  // expected-error @+1 {{with operand_layouts requires result_layouts}}
  %0 = enzymexla.jit_call @callee (%a) <{operand_layouts = [dense<0> : tensor<1xindex>]}> : (tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

llvm.func @callee(!llvm.ptr, !llvm.ptr)

func.func @missing_operand_layouts(%a: tensor<4xf32>) {
  // expected-error @+1 {{with result_layouts requires one operand_layouts entry per input}}
  %0 = enzymexla.jit_call @callee (%a) <{result_layouts = [dense<0> : tensor<1xindex>]}> : (tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

llvm.func @callee(!llvm.ptr, !llvm.ptr)

func.func @result_layouts_count(%a: tensor<4xf32>) {
  // expected-error @+1 {{expects one result_layouts entry per result, got 0 for 1 results}}
  %0 = enzymexla.jit_call @callee (%a) <{operand_layouts = [dense<0> : tensor<1xindex>], result_layouts = []}> : (tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

llvm.func @callee(!llvm.ptr)

func.func @aliased_result_layout(%a: tensor<2x3xf32>) {
  // expected-error @+1 {{result #0 must have the layout of operand #0 it aliases}}
  %0 = enzymexla.jit_call @callee (%a) <{operand_layouts = [dense<[0, 1]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return
}

// -----

llvm.func @callee(!llvm.ptr, !llvm.ptr)

func.func @aliased_twice(%a: tensor<4xf32>) {
  // expected-error @+1 {{result #0 aliases more than one operand}}
  %0 = enzymexla.jit_call @callee (%a, %a) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return
}
