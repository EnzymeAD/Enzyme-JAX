// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | stablehlo-translate --interpret

module {
  func.func private @constant_step(%x: tensor<f64>, %lim: tensor<i64>) -> tensor<f64> {
    %start = stablehlo.constant dense<0> : tensor<i64>
    %step = stablehlo.constant dense<3> : tensor<i64>
    %two = stablehlo.constant dense<2.0> : tensor<f64>
    %0:2 = stablehlo.while(%i = %start, %acc = %x) : tensor<i64>, tensor<f64>
    cond {
      %1 = stablehlo.compare LT, %i, %lim, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %i, %step : tensor<i64>
      %2 = stablehlo.multiply %acc, %two : tensor<f64>
      stablehlo.return %1, %2 : tensor<i64>, tensor<f64>
    }
    return %0#1 : tensor<f64>
  }

  func.func private @dynamic_step(%x: tensor<f64>, %start: tensor<i64>, %lim: tensor<i64>, %step: tensor<i64>) -> tensor<f64> {
    %two = stablehlo.constant dense<2.0> : tensor<f64>
    %0:2 = stablehlo.while(%i = %start, %acc = %x) : tensor<i64>, tensor<f64>
    cond {
      %1 = stablehlo.compare LT, %i, %lim, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %i, %step : tensor<i64>
      %2 = stablehlo.multiply %acc, %two : tensor<f64>
      stablehlo.return %1, %2 : tensor<i64>, tensor<f64>
    }
    return %0#1 : tensor<f64>
  }

  func.func @grad_constant_step(%x: tensor<f64>, %lim: tensor<i64>, %dr: tensor<f64>) -> tensor<f64> {
    %0 = enzyme.autodiff @constant_step(%x, %lim, %dr) <{activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<f64>, tensor<i64>, tensor<f64>) -> tensor<f64>
    return %0 : tensor<f64>
  }

  func.func @grad_dynamic_step(%x: tensor<f64>, %start: tensor<i64>, %lim: tensor<i64>, %step: tensor<i64>, %dr: tensor<f64>) -> tensor<f64> {
    %0 = enzyme.autodiff @dynamic_step(%x, %start, %lim, %step, %dr) <{activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<f64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<f64>) -> tensor<f64>
    return %0 : tensor<f64>
  }

  func.func @main() {
    %x = stablehlo.constant dense<1.0> : tensor<f64>
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c3 = stablehlo.constant dense<3> : tensor<i64>
    %c9 = stablehlo.constant dense<9> : tensor<i64>
    %c10 = stablehlo.constant dense<10> : tensor<i64>

    // The range is not a multiple of the step: 0, 3, 6, 9.
    %0 = func.call @grad_constant_step(%x, %c10, %x) : (tensor<f64>, tensor<i64>, tensor<f64>) -> tensor<f64>
    check.expect_almost_eq_const %0, dense<16.0> : tensor<f64>

    // The range is a multiple of the step: 0, 3, 6.
    %1 = func.call @grad_constant_step(%x, %c9, %x) : (tensor<f64>, tensor<i64>, tensor<f64>) -> tensor<f64>
    check.expect_almost_eq_const %1, dense<8.0> : tensor<f64>

    // The range is empty.
    %2 = func.call @grad_constant_step(%x, %c0, %x) : (tensor<f64>, tensor<i64>, tensor<f64>) -> tensor<f64>
    check.expect_almost_eq_const %2, dense<1.0> : tensor<f64>

    // 1, 4, 7.
    %3 = func.call @grad_dynamic_step(%x, %c1, %c9, %c3, %x) : (tensor<f64>, tensor<i64>, tensor<i64>, tensor<i64>, tensor<f64>) -> tensor<f64>
    check.expect_almost_eq_const %3, dense<8.0> : tensor<f64>
    return
  }
}

// CHECK-LABEL: func.func private @diffeconstant_step(
// CHECK-SAME:    %{{.+}}: tensor<f64>, [[LIMIT:%.+]]: tensor<i64>, %{{.+}}: tensor<f64>)
// CHECK:         [[RANGE:%.+]] = stablehlo.subtract [[LIMIT]], %{{.+}} : tensor<i64>
// CHECK:         [[ROUNDED:%.+]] = stablehlo.add [[RANGE]], %{{.+}} : tensor<i64>
// CHECK:         [[ITERS:%.+]] = stablehlo.divide [[ROUNDED]], %{{.+}} : tensor<i64>
// CHECK:         stablehlo.compare LT, %{{.+}}, [[ITERS]]

// CHECK-LABEL: func.func private @diffedynamic_step(
// CHECK-SAME:    %{{.+}}: tensor<f64>, [[START:%.+]]: tensor<i64>, [[LIMIT:%.+]]: tensor<i64>, [[STEP:%.+]]: tensor<i64>, %{{.+}}: tensor<f64>)
// CHECK:         [[ONE:%.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK:         [[RANGE:%.+]] = stablehlo.subtract [[LIMIT]], [[START]] : tensor<i64>
// CHECK:         [[STEP_MINUS_ONE:%.+]] = stablehlo.subtract [[STEP]], [[ONE]] : tensor<i64>
// CHECK:         [[ROUNDED:%.+]] = stablehlo.add [[RANGE]], [[STEP_MINUS_ONE]] : tensor<i64>
// CHECK:         [[ITERS:%.+]] = stablehlo.divide [[ROUNDED]], [[STEP]] : tensor<i64>
// CHECK:         stablehlo.compare LT, %{{.+}}, [[ITERS]]
