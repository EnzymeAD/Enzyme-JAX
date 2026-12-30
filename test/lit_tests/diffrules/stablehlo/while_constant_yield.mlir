// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math --arith-raise --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math --arith-raise --canonicalize | stablehlo-translate --interpret

// The second carried value starts out active, but the body yields a constant
// for it: its slot is active while the yielded value is not, so the reverse
// loop must not seed an adjoint for that constant.
// f(x) = x * x * 2^3, so f'(x) = 16x.

module {
  func.func @f(%arg0: tensor<f64>) -> tensor<f64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<4> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %0:3 = stablehlo.while(%iv = %c_1, %z = %arg0, %y = %arg0) : tensor<i64>, tensor<f64>, tensor<f64> attributes {enzyme.disable_mincut}
     cond {
      %1 = stablehlo.compare  LT, %iv, %c_0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %iv, %c : tensor<i64>
      %2 = stablehlo.multiply %z, %y : tensor<f64>
      %cst = stablehlo.constant dense<2.0> : tensor<f64>
      stablehlo.return %1, %2, %cst : tensor<i64>, tensor<f64>, tensor<f64>
    }
    return %0#1 : tensor<f64>
  }

  func.func @main() {
    %input = stablehlo.constant dense<1.5> : tensor<f64>
    %diffe = stablehlo.constant dense<1.0> : tensor<f64>
    %expected = stablehlo.constant dense<24.0> : tensor<f64>
    %r:2 = enzyme.autodiff @f(%input, %diffe) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)
    check.expect_almost_eq %r#1, %expected : tensor<f64>
    return
  }
}

// The adjoint of the constant yield is dropped: the reverse step derives both
// adjoints from the incoming adjoint of %z alone.

// CHECK-LABEL: func.func private @diffef(%arg0: tensor<f64>, %arg1: tensor<f64>)
// CHECK:         %[[REV:.+]]:4 = stablehlo.while(%{{[a-zA-Z0-9_]+}} = %{{[a-zA-Z0-9_]+}}, %[[ADJ:iterArg_[0-9]+]] = %arg1,
// CHECK:           %[[DZ:.+]] = stablehlo.multiply %[[ADJ]], %{{.+}} : tensor<f64>
// CHECK-NEXT:      %[[DY:.+]] = stablehlo.multiply %[[ADJ]], %{{.+}} : tensor<f64>
// CHECK:           stablehlo.return %{{.+}}, %[[DZ]], %[[DY]], %{{.+}} : tensor<i64>, tensor<f64>, tensor<f64>, tensor<i64>
// CHECK:         %[[DX:.+]] = stablehlo.add %[[REV]]#1, %[[REV]]#2 : tensor<f64>
// CHECK:         return %{{.+}}, %[[DX]] : tensor<f64>, tensor<f64>
