// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @add_two(%x: tensor<i64>) -> tensor<i64> {
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %r = stablehlo.add %x, %c2 : tensor<i64>
    return %r : tensor<i64>
  }

  // Per-element trip count: the batched loop must run for max(n) iterations
  // while elements that finished early keep their state.
  func.func private @count(%n: tensor<i64>) -> tensor<i64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %r:2 = "stablehlo.while"(%c0, %c0) ({
    ^bb0(%i: tensor<i64>, %a: tensor<i64>):
      %p = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    }, {
    ^bb0(%i: tensor<i64>, %a: tensor<i64>):
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %a1 = stablehlo.add %a, %c2 : tensor<i64>
      stablehlo.return %i1, %a1 : tensor<i64>, tensor<i64>
    }) : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
    return %r#1 : tensor<i64>
  }

  // A data dependent `if` inside the loop body: even iterations add 2, odd
  // iterations add 1.
  func.func private @count_if(%n: tensor<i64>) -> tensor<i64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %r:2 = "stablehlo.while"(%c0, %c0) ({
    ^bb0(%i: tensor<i64>, %a: tensor<i64>):
      %p = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    }, {
    ^bb0(%i: tensor<i64>, %a: tensor<i64>):
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %rem = stablehlo.remainder %i, %c2 : tensor<i64>
      %even = stablehlo.compare EQ, %rem, %c0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      %a1 = "stablehlo.if"(%even) ({
        %t = stablehlo.add %a, %c2 : tensor<i64>
        stablehlo.return %t : tensor<i64>
      }, {
        %f = stablehlo.add %a, %c1 : tensor<i64>
        stablehlo.return %f : tensor<i64>
      }) : (tensor<i1>) -> tensor<i64>
      stablehlo.return %i1, %a1 : tensor<i64>, tensor<i64>
    }) : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
    return %r#1 : tensor<i64>
  }

  // Nested while loops: outer runs n times, inner runs (i + 1) times adding 1.
  func.func private @nested_while(%n: tensor<i64>) -> tensor<i64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %r:2 = "stablehlo.while"(%c0, %c0) ({
    ^bb0(%i: tensor<i64>, %a: tensor<i64>):
      %p = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    }, {
    ^bb0(%i: tensor<i64>, %a: tensor<i64>):
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %inner:2 = "stablehlo.while"(%c0, %a) ({
      ^bb0(%j: tensor<i64>, %b: tensor<i64>):
        %q = stablehlo.compare LT, %j, %i1 : (tensor<i64>, tensor<i64>) -> tensor<i1>
        stablehlo.return %q : tensor<i1>
      }, {
      ^bb0(%j: tensor<i64>, %b: tensor<i64>):
        %j1 = stablehlo.add %j, %c1 : tensor<i64>
        %b1 = stablehlo.add %b, %c1 : tensor<i64>
        stablehlo.return %j1, %b1 : tensor<i64>, tensor<i64>
      }) : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
      stablehlo.return %i1, %inner#1 : tensor<i64>, tensor<i64>
    }) : (tensor<i64>, tensor<i64>) -> (tensor<i64>, tensor<i64>)
    return %r#1 : tensor<i64>
  }

  // Pure helper call + inner enzyme.batch inside a while loop.
  func.func private @call_in_while(%n: tensor<i64>, %v: tensor<2xi64>) -> tensor<2xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %r:2 = "stablehlo.while"(%c0, %v) ({
    ^bb0(%i: tensor<i64>, %acc: tensor<2xi64>):
      %p = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    }, {
    ^bb0(%i: tensor<i64>, %acc: tensor<2xi64>):
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %u0 = func.call @add_two(%i) : (tensor<i64>) -> tensor<i64>
      %b = stablehlo.broadcast_in_dim %u0, dims = [] : (tensor<i64>) -> tensor<2xi64>
      %inc = enzyme.batch @add_two(%acc) <{batch_shape = array<i64: 2>}> : (tensor<2xi64>) -> tensor<2xi64>
      %acc1 = stablehlo.add %inc, %b : tensor<2xi64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<2xi64>
    }) : (tensor<i64>, tensor<2xi64>) -> (tensor<i64>, tensor<2xi64>)
    return %r#1 : tensor<2xi64>
  }

  // Nested while loop inside a predicated if: inactive lanes use step = 0,
  // so they would loop forever unless the scoped active-lane mask disables them.
  func.func private @while_in_if(%pred: tensor<i1>, %n: tensor<i64>) -> tensor<i64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c99 = stablehlo.constant dense<99> : tensor<i64>
    %step = stablehlo.select %pred, %c1, %c0 : tensor<i1>, tensor<i64>
    %res = "stablehlo.if"(%pred) ({
      %r = "stablehlo.while"(%c0) ({
      ^bb0(%i: tensor<i64>):
        %q = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
        stablehlo.return %q : tensor<i1>
      }, {
      ^bb0(%i: tensor<i64>):
        %i1 = stablehlo.add %i, %step : tensor<i64>
        stablehlo.return %i1 : tensor<i64>
      }) : (tensor<i64>) -> tensor<i64>
      stablehlo.return %r : tensor<i64>
    }, {
      stablehlo.return %c99 : tensor<i64>
    }) : (tensor<i1>) -> tensor<i64>
    return %res : tensor<i64>
  }

  func.func @main() {
    %n = stablehlo.constant dense<[0, 3, 5, 2]> : tensor<4xi64>
    %0 = enzyme.batch @count(%n) <{batch_shape = array<i64: 4>}> : (tensor<4xi64>) -> tensor<4xi64>
    check.expect_eq_const %0, dense<[0, 6, 10, 4]> : tensor<4xi64>
    %1 = enzyme.batch @count_if(%n) <{batch_shape = array<i64: 4>}> : (tensor<4xi64>) -> tensor<4xi64>
    check.expect_eq_const %1, dense<[0, 5, 8, 3]> : tensor<4xi64>
    %2 = enzyme.batch @nested_while(%n) <{batch_shape = array<i64: 4>}> : (tensor<4xi64>) -> tensor<4xi64>
    check.expect_eq_const %2, dense<[0, 6, 15, 3]> : tensor<4xi64>
    %nv = stablehlo.constant dense<[0, 2]> : tensor<2xi64>
    %vv = stablehlo.constant dense<[[10, 20], [1, 2]]> : tensor<2x2xi64>
    %3 = enzyme.batch @call_in_while(%nv, %vv) <{batch_shape = array<i64: 2>}> : (tensor<2xi64>, tensor<2x2xi64>) -> tensor<2x2xi64>
    // iter 0 (i=0): [1,2]+2 -> [3,4] + (0+2) = [5,6]; iter 1 (i=1): [5,6]+2 -> [7,8] + (1+2) = [10,11]
    check.expect_eq_const %3, dense<[[10, 20], [10, 11]]> : tensor<2x2xi64>
    %wp = stablehlo.constant dense<[true, false, true]> : tensor<3xi1>
    %wn = stablehlo.constant dense<[3, 5, 1]> : tensor<3xi64>
    %4 = enzyme.batch @while_in_if(%wp, %wn) <{batch_shape = array<i64: 3>}> : (tensor<3xi1>, tensor<3xi64>) -> tensor<3xi64>
    check.expect_eq_const %4, dense<[3, 99, 1]> : tensor<3xi64>
    return
  }
}

// The batched loop is a single while over the whole batch: it iterates while
// any element is active, with no outer sequential loop over the batch.
// CHECK-LABEL: func.func private @batched_count(
// CHECK: stablehlo.while
// CHECK: stablehlo.reduce
// CHECK: stablehlo.or
// CHECK: stablehlo.select
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK-LABEL: func.func private @batched_count_if(
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.if
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK-LABEL: func.func private @batched_nested_while(
// CHECK: stablehlo.while
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK-LABEL: func.func private @batched_call_in_while(
// CHECK: stablehlo.while
// CHECK: stablehlo.reduce
// CHECK: stablehlo.select
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK-LABEL: func.func private @batched_while_in_if(
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.if
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK-NOT: stablehlo.dynamic_update_slice
