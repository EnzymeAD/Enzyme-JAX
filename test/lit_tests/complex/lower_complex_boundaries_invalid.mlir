// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --lower-complex-operations="concat-dimension=first pack-function-boundaries=true" %s
// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --lower-complex-operations="concat-dimension=last pack-function-boundaries=true" %s

// A packed argument feeding an op with no conversion fails the pass.
func.func @negative_argument_feeds_unconverted_op(%arg0: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.fft' on complex values}}
  %0 = stablehlo.fft %arg0, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// An mhlo.sharding that names dimensions cannot follow the packed argument.
// expected-error @+1 {{lower-complex-operations: cannot pack argument 0 of @negative_mhlo_sharding_per_dimension: its attribute 'mhlo.sharding' describes each dimension}}
func.func @negative_mhlo_sharding_per_dimension(%arg0: tensor<4x8xcomplex<f32>> {mhlo.sharding = "{devices=[2,1]<=[2]}"}) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.add %arg0, %arg0 : tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// Per-argument shardings held on the function cannot follow a packed argument.
// expected-error @+1 {{lower-complex-operations: cannot pack the boundary of @negative_distributed_argument_shardings: its attribute 'distributed.argument_shardings' describes each dimension}}
func.func @negative_distributed_argument_shardings(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> attributes {distributed.argument_shardings = []} {
  return %arg0 : tensor<4xcomplex<f32>>
}

// -----

// A function used as a composite's decomposition would change type under its
// user.
func.func private @decomposition(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %0 = stablehlo.add %arg0, %arg0 : tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

func.func @negative_composite_decomposition(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  // expected-error @+1 {{lower-complex-operations: @decomposition is referenced by 'stablehlo.composite', which pack-function-boundaries does not update to its packed signature}}
  %0 = stablehlo.composite "example.op" %arg0 {decomposition = @decomposition} : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// -----

// A function taken by func.constant would change type under its user.
func.func @negative_function_constant(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  // expected-error @+1 {{lower-complex-operations: @negative_function_constant is referenced by 'func.constant', which pack-function-boundaries does not update to its packed signature}}
  %0 = func.constant @negative_function_constant : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %1 = func.call_indirect %0(%arg0) : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %1 : tensor<4xcomplex<f32>>
}

// -----

// A func.constant in another function is found too.
func.func @packed_target(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  return %arg0 : tensor<4xcomplex<f32>>
}

func.func @negative_function_constant_elsewhere(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  // expected-error @+1 {{lower-complex-operations: @packed_target is referenced by 'func.constant', which pack-function-boundaries does not update to its packed signature}}
  %0 = func.constant @packed_target : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %1 = func.call_indirect %0(%arg0) : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %1 : tensor<4xcomplex<f32>>
}

// -----

// A sharding marker whose sharding is a tuple has no conversion.
func.func @negative_tuple_sharding_marker(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.custom_call' on complex values}}
  %0 = stablehlo.custom_call @Sharding(%arg0) {mhlo.sharding = "{{replicated}}"} : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}
