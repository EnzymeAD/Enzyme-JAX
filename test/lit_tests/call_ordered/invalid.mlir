// RUN: enzymexlamlir-opt %s -split-input-file -verify-diagnostics

func.func @no_token() {
  // expected-error @+1 {{expects a single !stablehlo.token block argument}}
  enzymexla.call_ordered {
  ^bb0(%x: tensor<f32>):
    %tok = stablehlo.after_all : !stablehlo.token
    enzymexla.call_ordered_yield %tok
  }
  return
}

// -----

func.func @result_mismatch(%a: tensor<f32>) {
  // expected-error @+1 {{yields values of types 'tensor<f32>' for results of types 'tensor<i32>'}}
  %r = enzymexla.call_ordered -> tensor<i32> {
  ^bb0(%tok: !stablehlo.token):
    enzymexla.call_ordered_yield %tok, %a : tensor<f32>
  }
  return
}
