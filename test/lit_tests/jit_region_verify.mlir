// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

func.func @valid(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %r:2 = "enzymexla.jit_region"(%a, %b) <{
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 1, operand_tuple_indices = []>,
      #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%ma: memref<4xf32, 1>, %mb: memref<4xf32>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
  return %r#0, %r#1 : tensor<4xf32>, tensor<4xf32>
}

// -----

func.func @block_argument_count(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{expects one block argument per input and result aliasing no input, got 0 for 1 inputs and 0 results}}
  %r = "enzymexla.jit_region"(%a) <{
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

func.func @block_argument_shape(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{block argument #0 of type 'memref<3xf32>' cannot hold input of type 'tensor<4xf32>'}}
  %r = "enzymexla.jit_region"(%a) <{
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%m: memref<3xf32>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

func.func @input_aliased_twice(%a: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  // expected-error @+1 {{input #0 is aliased by more than one result}}
  %r:2 = "enzymexla.jit_region"(%a) <{
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>,
      #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%m: memref<4xf32>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
  return %r#0, %r#1 : tensor<4xf32>, tensor<4xf32>
}

// -----

func.func @operand_attrs_count(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{expects one operand_attrs entry per input, got 2 for 1 inputs}}
  %r = "enzymexla.jit_region"(%a) <{
    operand_attrs = [{}, {}],
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%m: memref<4xf32>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

func.func @alias_out_of_range(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{output_operand_alias refers to operand 1, but there are only 1 inputs}}
  %r = "enzymexla.jit_region"(%a) <{
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%m: memref<4xf32>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

func.func @arg_attrs_size(%a: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @+1 {{expects one arg_attrs entry per block argument, got 2 for 1 arguments}}
  %r = "enzymexla.jit_region"(%a) <{
    arg_attrs = [{}, {}],
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%m: memref<4xf32>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// The result has its own buffer, the last block argument.
func.func @valid_unaliased(%a: tensor<4xf32>) -> (tensor<2xf64>, tensor<4xf32>) {
  %r:2 = "enzymexla.jit_region"(%a) <{
    arg_attrs = [{}, {llvm.noalias}],
    operand_layouts = [dense<0> : tensor<1xindex>],
    result_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>],
    output_operand_aliases = [
      #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 0, operand_tuple_indices = []>
    ]
  }> ({
  ^bb0(%ma: memref<4xf32>, %mr: memref<2xf64, 1>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> (tensor<2xf64>, tensor<4xf32>)
  return %r#0, %r#1 : tensor<2xf64>, tensor<4xf32>
}

// -----

func.func @unaliased_result_type(%a: tensor<4xf32>) -> tensor<2xf64> {
  // expected-error @+2 {{failed to infer returned types}}
  // expected-error @+1 {{inferred type(s) 'tensor<3xf64>' are incompatible with return type(s) of operation 'tensor<2xf64>'}}
  %r = "enzymexla.jit_region"(%a) ({
  ^bb0(%ma: memref<4xf32>, %mr: memref<3xf64>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<2xf64>
  return %r : tensor<2xf64>
}

// -----

func.func @missing_result_layouts(%a: tensor<4xf32>) -> tensor<2xf64> {
  // expected-error @+1 {{with operand_layouts requires result_layouts}}
  %r = "enzymexla.jit_region"(%a) <{operand_layouts = [dense<0> : tensor<1xindex>]}> ({
  ^bb0(%ma: memref<4xf32>, %mr: memref<2xf64>):
    enzymexla.jit_region_yield
  }) : (tensor<4xf32>) -> tensor<2xf64>
  return %r : tensor<2xf64>
}
