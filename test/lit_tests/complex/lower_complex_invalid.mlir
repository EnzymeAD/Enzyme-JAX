// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --lower-complex-operations="concat-dimension=first" %s
// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --lower-complex-operations="concat-dimension=last" %s

// A converted constant feeding an op with no conversion fails the pass.
func.func @negative_constant_feeds_unconverted_op() -> tensor<2xcomplex<f32>> {
  %0 = stablehlo.constant dense<[(1.000000e+00,2.000000e+00), (3.000000e+00,4.000000e+00)]> : tensor<2xcomplex<f32>>
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.reverse' on complex values}}
  %1 = stablehlo.reverse %0, dims = [0] : tensor<2xcomplex<f32>>
  return %1 : tensor<2xcomplex<f32>>
}

// -----

// An op with no conversion feeding a converted op fails the pass.
func.func @negative_unconverted_op_feeds_converted_op(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xf32> {
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.reverse' on complex values}}
  %0 = stablehlo.reverse %arg0, dims = [0] : tensor<2xcomplex<f32>>
  %1 = stablehlo.real %0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  return %1 : tensor<2xf32>
}

// -----

// Each op with no conversion that uses a converted value is reported.
func.func @negative_converted_value_has_several_users(%arg0: tensor<4xcomplex<f32>>) -> (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) {
  %0 = stablehlo.add %arg0, %arg0 : tensor<4xcomplex<f32>>
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.reverse' on complex values}}
  %1 = stablehlo.reverse %0, dims = [0] : tensor<4xcomplex<f32>>
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.negate' on complex values}}
  %2 = stablehlo.negate %0 : tensor<4xcomplex<f32>>
  return %1, %2 : tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>
}

// -----

// A reduction other than a sum has no conversion, so a converted input
// cannot feed it.
func.func @negative_converted_value_feeds_product(%re: tensor<4xf32>, %im: tensor<4xf32>, %one: tensor<complex<f32>>) -> tensor<complex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4xcomplex<f32>>
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.reduce' on complex values}}
  %0 = stablehlo.reduce(%c init: %one) applies stablehlo.multiply across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
  return %0 : tensor<complex<f32>>
}

// -----

// By default a sharding marker keeps its complex types, as the call it leads
// to does, so a converted value cannot feed it.
func.func @negative_converted_value_feeds_sharding_marker(%re: tensor<4xf32>, %im: tensor<4xf32>) -> tensor<4xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4xcomplex<f32>>
  %t = stablehlo.reshape %c : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.custom_call' on complex values}}
  %0 = stablehlo.custom_call @Sharding(%t) {mhlo.sharding = "{devices=[2]<=[2]}"} : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// -----

// By default a call keeps its complex types, so its result cannot feed a
// converted op.
func.func private @callee(tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>

func.func @negative_call_result_feeds_converted_op(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  // expected-error @+1 {{lower-complex-operations: no conversion of 'func.call' on complex values (pack-function-boundaries converts calls)}}
  %0 = func.call @callee(%arg0) : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %1 = stablehlo.add %0, %0 : tensor<4xcomplex<f32>>
  return %1 : tensor<4xcomplex<f32>>
}

// -----

// A scatter keeps its summing combiner whole, so a converted value feeding it
// is reported at the scatter.
func.func @negative_converted_value_feeds_scatter_add(%re: tensor<4xf32>, %im: tensor<4xf32>, %i: tensor<1x1xi64>, %u: tensor<1xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4xcomplex<f32>>
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.scatter' on complex values}}
  %0 = "stablehlo.scatter"(%c, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%x: tensor<complex<f32>>, %y: tensor<complex<f32>>):
    %sum = stablehlo.add %x, %y : tensor<complex<f32>>
    stablehlo.return %sum : tensor<complex<f32>>
  }) : (tensor<4xcomplex<f32>>, tensor<1x1xi64>, tensor<1xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}
