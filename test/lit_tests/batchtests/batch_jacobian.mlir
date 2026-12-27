// RUN: enzymexlamlir-opt %s --enzyme-batch --enzyme-batch-to-stablehlo | FileCheck %s --check-prefix=BATCH
// RUN: enzymexlamlir-opt %s --enzyme-batch --inline --enzyme-hlo-opt --enzyme='postpasses=arith-raise{stablehlo=true},enzyme-batch-to-stablehlo,canonicalize,cse,remove-unnecessary-enzyme-ops' --inline --canonicalize | FileCheck %s --check-prefix=DIFF
// RUN: enzymexlamlir-opt %s --enzyme-batch --inline --enzyme-hlo-opt --enzyme='postpasses=arith-raise{stablehlo=true},enzyme-batch-to-stablehlo,canonicalize,cse,remove-unnecessary-enzyme-ops' --inline --canonicalize | stablehlo-translate - --interpret
// RUN: enzymexlamlir-opt %s --enzyme-batch --enzyme='postpasses=arith-raise{stablehlo=true},enzyme-batch-to-stablehlo,canonicalize,cse,remove-unnecessary-enzyme-ops' --lower-enzymexla-math | stablehlo-translate - --interpret

// Reproduces EnzymeAD/Reactant.jl#3964: batching vector-mode forward and
// reverse differentiation (width > 1), including multi-dim batch shapes and
// control-flow loops.
module {
  func.func private @f(%u: tensor<2xf64>) -> tensor<2xf64> {
    %A = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf64>
    %Au = stablehlo.dot_general %A, %u, contracting_dims = [1] x [0] : (tensor<2x2xf64>, tensor<2xf64>) -> tensor<2xf64>
    %u2 = stablehlo.multiply %u, %u : tensor<2xf64>
    %res = stablehlo.add %Au, %u2 : tensor<2xf64>
    return %res : tensor<2xf64>
  }

  func.func private @inner_fwd_jac(%x: tensor<2xf64>) -> tensor<2x2xf64> {
    %seed = stablehlo.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf64>
    %J = enzyme.fwddiff @f(%x, %seed) <{
      width = 2 : i64,
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %J : tensor<2x2xf64>
  }

  func.func private @f_rev(%u: tensor<2xf64>) -> tensor<2xf64> {
    %u2 = stablehlo.multiply %u, %u : tensor<2xf64>
    %c = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf64>
    %res = stablehlo.multiply %c, %u2 : tensor<2xf64>
    return %res : tensor<2xf64>
  }

  func.func private @inner_rev_jac(%x: tensor<2xf64>) -> tensor<2x2xf64> {
    %seed = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf64>
    %JT = enzyme.autodiff @f_rev(%x, %seed) <{
      width = 2 : i64,
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %JT : tensor<2x2xf64>
  }

  func.func private @f_diag(%u: tensor<2xf64>) -> tensor<2xf64> {
    %u2 = stablehlo.multiply %u, %u : tensor<2xf64>
    %one = stablehlo.constant dense<1.0> : tensor<2xf64>
    %res = stablehlo.add %u2, %one : tensor<2xf64>
    return %res : tensor<2xf64>
  }

  func.func private @while_jac(%x: tensor<2xf64>) -> tensor<2x2xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %init_j = stablehlo.constant dense<0.0> : tensor<2x2xf64>
    %seed = stablehlo.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf64>
    %res:3 = stablehlo.while(%iter = %c0, %cur = %x, %acc = %init_j) : tensor<i64>, tensor<2xf64>, tensor<2x2xf64>
     cond {
      %cond = stablehlo.compare LT, %iter, %c2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next_iter = stablehlo.add %iter, %c1 : tensor<i64>
      %jac = enzyme.fwddiff @f_diag(%cur, %seed) <{
        width = 2 : i64,
        activity = [#enzyme.activity<enzyme_dup>],
        ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
      }> : (tensor<2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      %jac_t = stablehlo.transpose %jac, dims = [1, 0] : (tensor<2x2xf64>) -> tensor<2x2xf64>
      %new_acc = stablehlo.add %acc, %jac_t : tensor<2x2xf64>
      %one = stablehlo.constant dense<1.0> : tensor<2xf64>
      %next_cur = stablehlo.add %cur, %one : tensor<2xf64>
      stablehlo.return %next_iter, %next_cur, %new_acc : tensor<i64>, tensor<2xf64>, tensor<2x2xf64>
    }
    return %res#2 : tensor<2x2xf64>
  }

  func.func private @while_jac_var_trip(%n: tensor<i64>, %x: tensor<2xf64>) -> tensor<2x2xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %init_j = stablehlo.constant dense<0.0> : tensor<2x2xf64>
    %seed = stablehlo.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf64>
    %res:3 = stablehlo.while(%iter = %c0, %cur = %x, %acc = %init_j) : tensor<i64>, tensor<2xf64>, tensor<2x2xf64>
     cond {
      %cond = stablehlo.compare LT, %iter, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next_iter = stablehlo.add %iter, %c1 : tensor<i64>
      %jac = enzyme.fwddiff @f_diag(%cur, %seed) <{
        width = 2 : i64,
        activity = [#enzyme.activity<enzyme_dup>],
        ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
      }> : (tensor<2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
      %jac_t = stablehlo.transpose %jac, dims = [1, 0] : (tensor<2x2xf64>) -> tensor<2x2xf64>
      %new_acc = stablehlo.add %acc, %jac_t : tensor<2x2xf64>
      %one = stablehlo.constant dense<1.0> : tensor<2xf64>
      %next_cur = stablehlo.add %cur, %one : tensor<2xf64>
      stablehlo.return %next_iter, %next_cur, %new_acc : tensor<i64>, tensor<2xf64>, tensor<2x2xf64>
    }
    return %res#2 : tensor<2x2xf64>
  }

  func.func private @mid_fwd_jac(%x: tensor<2x2xf64>) -> tensor<2x2x2xf64> {
    %0 = enzyme.batch @inner_fwd_jac(%x) <{batch_shape = array<i64: 2>}> : (tensor<2x2xf64>) -> tensor<2x2x2xf64>
    return %0 : tensor<2x2x2xf64>
  }

  func.func @main() {
    // 1. Exact MWE layout from Reactant.jl#3964 with asymmetric Jacobian.
    %arg = stablehlo.constant dense<[[1.0, 1.5, 2.0, 2.5], [2.0, 2.5, 3.0, 3.5]]> : tensor<2x4xf64>
    %x = stablehlo.transpose %arg, dims = [1, 0] : (tensor<2x4xf64>) -> tensor<4x2xf64>
    %bjac = enzyme.batch @inner_fwd_jac(%x) <{batch_shape = array<i64: 4>}> : (tensor<4x2xf64>) -> tensor<4x2x2xf64>
    %out = stablehlo.transpose %bjac, dims = [1, 2, 0] : (tensor<4x2x2xf64>) -> tensor<2x2x4xf64>
    // For f(u) = [[1, 2], [3, 4]] @ u + u^2:
    // J(u) * e0 = [1 + 2*u0, 3], J(u) * e1 = [2, 4 + 2*u1]
    check.expect_eq_const %out, dense<[[[3.0, 4.0, 5.0, 6.0], [3.0, 3.0, 3.0, 3.0]], [[2.0, 2.0, 2.0, 2.0], [8.0, 9.0, 10.0, 11.0]]]> : tensor<2x2x4xf64>

    // 2. 2D batch_shape = [2, 2] with vector-mode reverse autodiff (width = 2).
    %x2d = stablehlo.constant dense<[[[1.0, 2.0], [1.5, 2.5]], [[2.0, 3.0], [2.5, 3.5]]]> : tensor<2x2x2xf64>
    %bjac_rev = enzyme.batch @inner_rev_jac(%x2d) <{batch_shape = array<i64: 2, 2>}> : (tensor<2x2x2xf64>) -> tensor<2x2x2x2xf64>
    // For f_rev([u0, u1]) = [u0^2, 2*u1^2] and seeds [[1, 2], [3, 4]]:
    // width 0: [2*u0, 8*u1], width 1: [6*u0, 16*u1]
    check.expect_eq_const %bjac_rev, dense<[
      [[[2.0, 16.0], [6.0, 32.0]], [[3.0, 20.0], [9.0, 40.0]]],
      [[[4.0, 24.0], [12.0, 48.0]], [[5.0, 28.0], [15.0, 56.0]]]
    ]> : tensor<2x2x2x2xf64>

    // 3. Vector-mode forward Jacobian inside a stablehlo.while loop under batch.
    %xw = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf64>
    %outw = enzyme.batch @while_jac(%xw) <{batch_shape = array<i64: 2>}> : (tensor<2x2xf64>) -> tensor<2x2x2xf64>
    // Iter 0: diag(2*x), Iter 1: diag(2*(x+1)) -> sum = diag(4*x + 2)
    check.expect_eq_const %outw, dense<[[[6.0, 0.0], [0.0, 10.0]], [[14.0, 0.0], [0.0, 18.0]]]> : tensor<2x2x2xf64>

    // 4. Nested enzyme.batch of enzyme.batch of vector-mode forward Jacobian.
    %bnested = enzyme.batch @mid_fwd_jac(%x2d) <{batch_shape = array<i64: 2>}> : (tensor<2x2x2xf64>) -> tensor<2x2x2x2xf64>
    // J(u) * e0 = [1 + 2*u0, 3], J(u) * e1 = [2, 4 + 2*u1]
    check.expect_eq_const %bnested, dense<[
      [[[3.0, 3.0], [2.0, 8.0]], [[4.0, 3.0], [2.0, 9.0]]],
      [[[5.0, 3.0], [2.0, 10.0]], [[6.0, 3.0], [2.0, 11.0]]]
    ]> : tensor<2x2x2x2xf64>
    // 5. Data-dependent trip count while loop containing vector-mode enzyme.fwddiff.
    %nw = stablehlo.constant dense<[0, 2, 1]> : tensor<3xi64>
    %xwv = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf64>
    %outwv = enzyme.batch @while_jac_var_trip(%nw, %xwv) <{batch_shape = array<i64: 3>}> : (tensor<3xi64>, tensor<3x2xf64>) -> tensor<3x2x2xf64>
    // n=0 -> 0; n=2 -> diag(4*[3,4]+2) = diag([14, 18]); n=1 -> diag(2*[5,6]) = diag([10, 12])
    check.expect_eq_const %outwv, dense<[
      [[0.0, 0.0], [0.0, 0.0]],
      [[14.0, 0.0], [0.0, 18.0]],
      [[10.0, 0.0], [0.0, 12.0]]
    ]> : tensor<3x2x2xf64>
    return
  }
}

// BATCH-LABEL: func.func private @batched_inner_fwd_jac{{.*}}(%arg0: tensor<4x2xf64>) -> tensor<4x2x2xf64>
// BATCH:         %[[BCAST:.*]] = stablehlo.broadcast_in_dim {{.*}} : (tensor<2x2xf64>) -> tensor<4x2x2xf64>
// BATCH-NEXT:    %[[SEED_T:.*]] = stablehlo.transpose %[[BCAST]], dims = [1, 0, 2] : (tensor<4x2x2xf64>) -> tensor<2x4x2xf64>
// BATCH-NEXT:    %[[FWD:.*]] = enzyme.fwddiff @batched_f{{.*}}(%arg0, %[[SEED_T]]) <activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2> : (tensor<4x2xf64>, tensor<2x4x2xf64>) -> tensor<2x4x2xf64>
// BATCH-NEXT:    %[[RES:.*]] = stablehlo.transpose %[[FWD]], dims = [1, 0, 2] : (tensor<2x4x2xf64>) -> tensor<4x2x2xf64>
// BATCH-NEXT:    return %[[RES]] : tensor<4x2x2xf64>

// BATCH-LABEL: func.func private @batched_inner_rev_jac(%arg0: tensor<2x2x2xf64>) -> tensor<2x2x2x2xf64>
// BATCH:         %[[RSEED_T:.*]] = stablehlo.transpose {{.*}}, dims = [2, 0, 1, 3] : (tensor<2x2x2x2xf64>) -> tensor<2x2x2x2xf64>
// BATCH-NEXT:    %[[REV:.*]] = enzyme.autodiff @batched_f_rev(%arg0, %[[RSEED_T]]) <activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>], width = 2> : (tensor<2x2x2xf64>, tensor<2x2x2x2xf64>) -> tensor<2x2x2x2xf64>
// BATCH-NEXT:    %[[RRES:.*]] = stablehlo.transpose %[[REV]], dims = [1, 2, 0, 3] : (tensor<2x2x2x2xf64>) -> tensor<2x2x2x2xf64>
// BATCH-NEXT:    return %[[RRES]] : tensor<2x2x2x2xf64>

// BATCH-LABEL: func.func private @batched_while_jac_var_trip(
// BATCH:         stablehlo.while
// BATCH:         enzyme.fwddiff
// BATCH:         stablehlo.select
// BATCH-NOT:     stablehlo.dynamic_slice
// BATCH-NOT:     stablehlo.dynamic_update_slice

// DIFF-LABEL: func.func @main()
// DIFF-NOT:     enzyme.fwddiff
// DIFF-NOT:     enzyme.autodiff
// DIFF-NOT:     enzyme.batch
// DIFF-NOT:     enzyme.transpose
// DIFF:         check.expect_eq_const
