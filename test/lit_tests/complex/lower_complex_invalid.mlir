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

// A converted op in a while body meets the loop's complex carry on both sides.
func.func @negative_converted_op_in_while_body(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.while' on complex values}}
  %0:2 = stablehlo.while(%i = %c0, %v = %arg0) : tensor<i32>, tensor<4xcomplex<f32>>
   cond {
    %c3 = stablehlo.constant dense<3> : tensor<i32>
    %p = stablehlo.compare LT, %i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %w = stablehlo.add %v, %v : tensor<4xcomplex<f32>>
    // expected-error @+1 {{lower-complex-operations: no conversion of 'stablehlo.return' on complex values}}
    stablehlo.return %i, %w : tensor<i32>, tensor<4xcomplex<f32>>
  }
  return %0#1 : tensor<4xcomplex<f32>>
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
