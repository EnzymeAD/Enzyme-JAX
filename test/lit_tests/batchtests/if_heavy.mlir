// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @heavy_both_branches(%pred: tensor<i1>, %a: tensor<2x2xf64>, %b: tensor<2x2xf64>, %x: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %result = "stablehlo.if"(%pred) ({
      %t = stablehlo.dot_general %a, %x, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      stablehlo.return %t : tensor<2x2xf64>
    }, {
      %f = stablehlo.dot_general %b, %x, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      stablehlo.return %f : tensor<2x2xf64>
    }) : (tensor<i1>) -> tensor<2x2xf64>
    return %result : tensor<2x2xf64>
  }

  func.func private @heavy_one_branch(%pred: tensor<i1>, %a: tensor<2x2xf64>, %x: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %result = "stablehlo.if"(%pred) ({
      %t = stablehlo.dot_general %a, %x, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      stablehlo.return %t : tensor<2x2xf64>
    }, {
      stablehlo.return %x : tensor<2x2xf64>
    }) : (tensor<i1>) -> tensor<2x2xf64>
    return %result : tensor<2x2xf64>
  }

  func.func private @heavy_no_guard(%pred: tensor<i1>, %a: tensor<2x2xf64>, %b: tensor<2x2xf64>, %x: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %result = "stablehlo.if"(%pred) ({
      %t = stablehlo.dot_general %a, %x, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      stablehlo.return %t : tensor<2x2xf64>
    }, {
      %f = stablehlo.dot_general %b, %x, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      stablehlo.return %f : tensor<2x2xf64>
    }) {enzymexla.if_branch_guard = false} : (tensor<i1>) -> tensor<2x2xf64>
    return %result : tensor<2x2xf64>
  }

  func.func private @heavy_disable_batch_cf(%pred: tensor<i1>, %a: tensor<2x2xf64>, %b: tensor<2x2xf64>, %x: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %result = "stablehlo.if"(%pred) ({
      %t = stablehlo.dot_general %a, %x, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      stablehlo.return %t : tensor<2x2xf64>
    }, {
      %f = stablehlo.dot_general %b, %x, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      stablehlo.return %f : tensor<2x2xf64>
    }) {enzymexla.batch_control_flow = false} : (tensor<i1>) -> tensor<2x2xf64>
    return %result : tensor<2x2xf64>
  }

  func.func @main() {
    %a = stablehlo.constant dense<[[[2.0, 0.0], [0.0, 2.0]], [[3.0, 0.0], [0.0, 3.0]]]> : tensor<2x2x2xf64>
    %b = stablehlo.constant dense<[[[5.0, 0.0], [0.0, 5.0]], [[7.0, 0.0], [0.0, 7.0]]]> : tensor<2x2x2xf64>
    %x = stablehlo.constant dense<[[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]]> : tensor<2x2x2xf64>

    %all_true = stablehlo.constant dense<[true, true]> : tensor<2xi1>
    %all_false = stablehlo.constant dense<[false, false]> : tensor<2xi1>
    %mixed = stablehlo.constant dense<[true, false]> : tensor<2xi1>

    %both_t = enzyme.batch @heavy_both_branches(%all_true, %a, %b, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %both_t, dense<[[[2.0, 4.0], [6.0, 8.0]], [[3.0, 6.0], [9.0, 12.0]]]> : tensor<2x2x2xf64>

    %both_f = enzyme.batch @heavy_both_branches(%all_false, %a, %b, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %both_f, dense<[[[5.0, 10.0], [15.0, 20.0]], [[7.0, 14.0], [21.0, 28.0]]]> : tensor<2x2x2xf64>

    %both_m = enzyme.batch @heavy_both_branches(%mixed, %a, %b, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %both_m, dense<[[[2.0, 4.0], [6.0, 8.0]], [[7.0, 14.0], [21.0, 28.0]]]> : tensor<2x2x2xf64>

    %one_f = enzyme.batch @heavy_one_branch(%all_false, %a, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %one_f, dense<[[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]]> : tensor<2x2x2xf64>

    %one_t = enzyme.batch @heavy_one_branch(%all_true, %a, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %one_t, dense<[[[2.0, 4.0], [6.0, 8.0]], [[3.0, 6.0], [9.0, 12.0]]]> : tensor<2x2x2xf64>

    %one_m = enzyme.batch @heavy_one_branch(%mixed, %a, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %one_m, dense<[[[2.0, 4.0], [6.0, 8.0]], [[1.0, 2.0], [3.0, 4.0]]]> : tensor<2x2x2xf64>

    %ng_m = enzyme.batch @heavy_no_guard(%mixed, %a, %b, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %ng_m, dense<[[[2.0, 4.0], [6.0, 8.0]], [[7.0, 14.0], [21.0, 28.0]]]> : tensor<2x2x2xf64>

    %dis_m = enzyme.batch @heavy_disable_batch_cf(%mixed, %a, %b, %x) <{batch_shape = array<i64: 2>}> : (tensor<2xi1>, tensor<2x2x2xf64>, tensor<2x2x2xf64>, tensor<2x2x2xf64>) -> tensor<2x2x2xf64>
    check.expect_eq_const %dis_m, dense<[[[2.0, 4.0], [6.0, 8.0]], [[7.0, 14.0], [21.0, 28.0]]]> : tensor<2x2x2xf64>
    return
  }
}

// CHECK-LABEL: func.func private @batched_heavy_both_branches(
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK:         stablehlo.reduce(%arg0 init: {{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<2xi1>, tensor<i1>) -> tensor<i1>
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK:         "stablehlo.if"(
// CHECK:           stablehlo.dot_general
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK:         stablehlo.not %arg0 : tensor<2xi1>
// CHECK:         stablehlo.reduce({{.+}} init: {{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<2xi1>, tensor<i1>) -> tensor<i1>
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK:         "stablehlo.if"(
// CHECK:           stablehlo.dot_general
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK:         stablehlo.select
// CHECK:         return

// CHECK-LABEL: func.func private @batched_heavy_one_branch(
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK-NOT:     stablehlo.not
// CHECK:         stablehlo.reduce(%arg0 init: {{.+}}) applies stablehlo.or across dimensions = [0] : (tensor<2xi1>, tensor<i1>) -> tensor<i1>
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK-NOT:     stablehlo.not
// CHECK:         "stablehlo.if"(
// CHECK:           stablehlo.dot_general
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK-NOT:     stablehlo.not
// CHECK:         stablehlo.select
// CHECK:         return

// CHECK-LABEL: func.func private @batched_heavy_no_guard(
// CHECK-NOT:     stablehlo.reduce
// CHECK-NOT:     "stablehlo.if"
// CHECK:         stablehlo.dot_general
// CHECK-NOT:     stablehlo.reduce
// CHECK-NOT:     "stablehlo.if"
// CHECK:         stablehlo.dot_general
// CHECK-NOT:     stablehlo.reduce
// CHECK-NOT:     "stablehlo.if"
// CHECK:         stablehlo.select
// CHECK:         return

// CHECK-LABEL: func.func private @batched_heavy_disable_batch_cf(
// CHECK:         stablehlo.while
// CHECK:         stablehlo.dynamic_slice
// CHECK:         return
