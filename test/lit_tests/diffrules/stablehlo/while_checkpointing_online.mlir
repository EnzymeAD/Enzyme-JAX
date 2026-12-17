// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math --arith-raise --lower-enzymexla-math --canonicalize 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math --arith-raise --lower-enzymexla-math --canonicalize | stablehlo-translate --interpret

module {
  func.func @without_checkpointing(%arg0: tensor<f64>) -> tensor<f64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<9> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %0:2 = stablehlo.while(%iterArg = %c_1, %iterArg_2 = %arg0) : tensor<i64>, tensor<f64> attributes {enzyme.disable_mincut}
     cond {
      %1 = stablehlo.compare  LT, %iterArg, %c_0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %iterArg, %c : tensor<i64>
      %2 = stablehlo.convert %1 : (tensor<i64>) -> tensor<f64>
      %3 = stablehlo.multiply %iterArg_2, %2 : tensor<f64>
      stablehlo.return %1, %3 : tensor<i64>, tensor<f64>
    }
    return %0#1 : tensor<f64>
  }

  func.func @with_online_checkpointing(%arg0: tensor<f64>) -> tensor<f64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<9> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %0:2 = stablehlo.while(%iterArg = %c_1, %iterArg_2 = %arg0) : tensor<i64>, tensor<f64> attributes {enzyme.disable_mincut, enzyme.enable_checkpointing = true, enzyme.online_checkpointing, enzyme.checkpoint_period = 3 : i64}
     cond {
      %1 = stablehlo.compare  LT, %iterArg, %c_0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %iterArg, %c : tensor<i64>
      %2 = stablehlo.convert %1 : (tensor<i64>) -> tensor<f64>
      %3 = stablehlo.multiply %iterArg_2, %2 : tensor<f64>
      stablehlo.return %1, %3 : tensor<i64>, tensor<f64>
    }
    return %0#1 : tensor<f64>
  }

  // x <- sin(x), 20 times.  Budget 4: the Online_r2 schedule covers (4+2)(4+1)/2 = 15 steps, so this
  // runs past it.  The forward must keep stepping (earlier it stopped at the end of the schedule, giving
  // a wrong primal and gradient) and the reverse recomputes from the last checkpoint.
  func.func @sin_loop_reference(%arg0: tensor<f64>) -> tensor<f64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<20> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %0:2 = stablehlo.while(%iterArg = %c_1, %iterArg_2 = %arg0) : tensor<i64>, tensor<f64> attributes {enzyme.disable_mincut}
     cond {
      %1 = stablehlo.compare  LT, %iterArg, %c_0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %iterArg, %c : tensor<i64>
      %2 = stablehlo.sine %iterArg_2 : tensor<f64>
      stablehlo.return %1, %2 : tensor<i64>, tensor<f64>
    }
    return %0#1 : tensor<f64>
  }

  func.func @sin_loop_online_past_capacity(%arg0: tensor<f64>) -> tensor<f64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<20> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %0:2 = stablehlo.while(%iterArg = %c_1, %iterArg_2 = %arg0) : tensor<i64>, tensor<f64> attributes {enzyme.disable_mincut, enzyme.enable_checkpointing = true, enzyme.online_checkpointing, enzyme.checkpoint_period = 4 : i64}
     cond {
      %1 = stablehlo.compare  LT, %iterArg, %c_0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %iterArg, %c : tensor<i64>
      %2 = stablehlo.sine %iterArg_2 : tensor<f64>
      stablehlo.return %1, %2 : tensor<i64>, tensor<f64>
    }
    return %0#1 : tensor<f64>
  }

  // The loop also carries an (inactive) complex tensor, as FFT-based pressure solvers do. Every carried
  // value is checkpointed, so the checkpoint buffers must be creatable for complex element types.
  func.func @complex_carry_reference(%arg0: tensor<f64>) -> tensor<f64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<7> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %z0 = stablehlo.constant dense<(1.0, 0.5)> : tensor<2xcomplex<f64>>
    %w = stablehlo.constant dense<(0.0, 1.0)> : tensor<2xcomplex<f64>>
    %0:3 = stablehlo.while(%iterArg = %c_1, %iterArg_2 = %arg0, %iterArg_3 = %z0) : tensor<i64>, tensor<f64>, tensor<2xcomplex<f64>> attributes {enzyme.disable_mincut}
     cond {
      %1 = stablehlo.compare  LT, %iterArg, %c_0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %iterArg, %c : tensor<i64>
      %2 = stablehlo.sine %iterArg_2 : tensor<f64>
      %3 = stablehlo.multiply %iterArg_3, %w : tensor<2xcomplex<f64>>
      stablehlo.return %1, %2, %3 : tensor<i64>, tensor<f64>, tensor<2xcomplex<f64>>
    }
    return %0#1 : tensor<f64>
  }

  func.func @complex_carry_online(%arg0: tensor<f64>) -> tensor<f64> {
    %c = stablehlo.constant dense<1> : tensor<i64>
    %c_0 = stablehlo.constant dense<7> : tensor<i64>
    %c_1 = stablehlo.constant dense<0> : tensor<i64>
    %z0 = stablehlo.constant dense<(1.0, 0.5)> : tensor<2xcomplex<f64>>
    %w = stablehlo.constant dense<(0.0, 1.0)> : tensor<2xcomplex<f64>>
    %0:3 = stablehlo.while(%iterArg = %c_1, %iterArg_2 = %arg0, %iterArg_3 = %z0) : tensor<i64>, tensor<f64>, tensor<2xcomplex<f64>> attributes {enzyme.disable_mincut, enzyme.enable_checkpointing = true, enzyme.online_checkpointing, enzyme.checkpoint_period = 3 : i64}
     cond {
      %1 = stablehlo.compare  LT, %iterArg, %c_0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.add %iterArg, %c : tensor<i64>
      %2 = stablehlo.sine %iterArg_2 : tensor<f64>
      %3 = stablehlo.multiply %iterArg_3, %w : tensor<2xcomplex<f64>>
      stablehlo.return %1, %2, %3 : tensor<i64>, tensor<f64>, tensor<2xcomplex<f64>>
    }
    return %0#1 : tensor<f64>
  }

  func.func @without_checkpointing_diff(%arg0: tensor<f64>, %arg1: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
    %diffe:2 = enzyme.autodiff @without_checkpointing(%arg0, %arg1) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)
    return %diffe#0, %diffe#1 : tensor<f64>, tensor<f64>
  }

  func.func @with_online_checkpointing_diff(%arg0: tensor<f64>, %arg1: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
    %diffe:2 = enzyme.autodiff @with_online_checkpointing(%arg0, %arg1) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)
    return %diffe#0, %diffe#1 : tensor<f64>, tensor<f64>
  }

  func.func @main() {
    %input = stablehlo.constant dense<1.0000001> : tensor<f64>
    %diffe = stablehlo.constant dense<1.0> : tensor<f64>

    %diffe_online:2 = enzyme.autodiff @with_online_checkpointing(%input, %diffe) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)

    %diffe_no_checkpointing:2 = enzyme.autodiff @without_checkpointing(%input, %diffe) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)

    check.expect_almost_eq %diffe_online#0, %diffe_no_checkpointing#0 : tensor<f64>
    check.expect_almost_eq %diffe_online#1, %diffe_no_checkpointing#1 : tensor<f64>

    %x = stablehlo.constant dense<1.0> : tensor<f64>
    %past:2 = enzyme.autodiff @sin_loop_online_past_capacity(%x, %diffe) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)
    %ref:2 = enzyme.autodiff @sin_loop_reference(%x, %diffe) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)
    check.expect_almost_eq %past#0, %ref#0 : tensor<f64>
    check.expect_almost_eq %past#1, %ref#1 : tensor<f64>

    %cplx:2 = enzyme.autodiff @complex_carry_online(%x, %diffe) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)
    %cplx_ref:2 = enzyme.autodiff @complex_carry_reference(%x, %diffe) <{
      activity=[#enzyme.activity<enzyme_active>],
      ret_activity=[#enzyme.activity<enzyme_active>]
    }> : (tensor<f64>, tensor<f64>) -> (tensor<f64>, tensor<f64>)
    check.expect_almost_eq %cplx#0, %cplx_ref#0 : tensor<f64>
    check.expect_almost_eq %cplx#1, %cplx_ref#1 : tensor<f64>

    return
  }
}

// CHECK: func.func @with_online_checkpointing_diff
