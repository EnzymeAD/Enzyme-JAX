// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --symbol-dce --canonicalize --remove-unnecessary-enzyme-ops --enzyme-hlo-generate-td="patterns=lower_wrap" --transform-interpreter --enzyme-hlo-remove-transform --inline --canonicalize --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @wrap(%input: tensor<10x5xf32>) -> tensor<14x5xf32> {
    %res = "enzymexla.wrap"(%input) <{
      lhs = 1 : i64,
      rhs = 3 : i64,
      dimension = 0 : i64
    }> : (tensor<10x5xf32>) -> tensor<14x5xf32>
    return %res : tensor<14x5xf32>
  }

  // CHECK-LABEL: func.func private @diffewrap(
  // CHECK-SAME: %[[INPUT:.+]]: tensor<10x5xf32>, %[[DRET:.+]]: tensor<14x5xf32>) -> tensor<10x5xf32>
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[LHS_SLICE:.+]] = stablehlo.slice %[[DRET]] [0:1, 0:5] : (tensor<14x5xf32>) -> tensor<1x5xf32>
  // CHECK-NEXT: %[[LHS_PAD:.+]] = stablehlo.pad %[[LHS_SLICE]], %[[ZERO]], low = [9, 0], high = [0, 0], interior = [0, 0] : (tensor<1x5xf32>, tensor<f32>) -> tensor<10x5xf32>
  // CHECK-NEXT: %[[RHS_SLICE:.+]] = stablehlo.slice %[[DRET]] [11:14, 0:5] : (tensor<14x5xf32>) -> tensor<3x5xf32>
  // CHECK-NEXT: %[[RHS_PAD:.+]] = stablehlo.pad %[[RHS_SLICE]], %[[ZERO]], low = [0, 0], high = [7, 0], interior = [0, 0] : (tensor<3x5xf32>, tensor<f32>) -> tensor<10x5xf32>
  // CHECK-NEXT: %[[HALOS:.+]] = stablehlo.add %[[LHS_PAD]], %[[RHS_PAD]] : tensor<10x5xf32>
  // CHECK-NEXT: %[[MID:.+]] = stablehlo.slice %[[DRET]] [1:11, 0:5] : (tensor<14x5xf32>) -> tensor<10x5xf32>
  // CHECK-NEXT: %[[SUM:.+]] = stablehlo.add %[[HALOS]], %[[MID]] : tensor<10x5xf32>
  // CHECK-NEXT: return %[[SUM]] : tensor<10x5xf32>
  func.func private @rev(%input: tensor<10x5xf32>, %dret: tensor<14x5xf32>) -> tensor<10x5xf32> {
    %res = enzyme.autodiff @wrap(%input, %dret) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<10x5xf32>, tensor<14x5xf32>) -> tensor<10x5xf32>
    return %res : tensor<10x5xf32>
  }

  // CHECK-LABEL: func.func private @fwddiffewrap(
  // CHECK-SAME: %[[INPUT:.+]]: tensor<10x5xf32>, %[[DINPUT:.+]]: tensor<10x5xf32>) -> (tensor<14x5xf32>, tensor<14x5xf32>)
  // CHECK-NEXT: %[[TANGENT:.+]] = "enzymexla.wrap"(%[[DINPUT]]) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 3 : i64}> : (tensor<10x5xf32>) -> tensor<14x5xf32>
  // CHECK-NEXT: %[[PRIMAL:.+]] = "enzymexla.wrap"(%[[INPUT]]) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 3 : i64}> : (tensor<10x5xf32>) -> tensor<14x5xf32>
  // CHECK-NEXT: return %[[PRIMAL]], %[[TANGENT]] : tensor<14x5xf32>, tensor<14x5xf32>
  func.func private @fwd(%input: tensor<10x5xf32>, %dinput: tensor<10x5xf32>) -> (tensor<14x5xf32>, tensor<14x5xf32>) {
    %res:2 = enzyme.fwddiff @wrap(%input, %dinput) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (tensor<10x5xf32>, tensor<10x5xf32>) -> (tensor<14x5xf32>, tensor<14x5xf32>)
    return %res#0, %res#1 : tensor<14x5xf32>, tensor<14x5xf32>
  }

  // A constant input has a zero tangent: no tangent wrap is emitted.
  // CHECK-LABEL: func.func private @fwddiffewrap_0(
  // CHECK-SAME: %[[INPUT:.+]]: tensor<10x5xf32>) -> (tensor<14x5xf32>, tensor<14x5xf32>)
  // CHECK-NEXT: %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<14x5xf32>
  // CHECK-NEXT: %[[PRIMAL:.+]] = "enzymexla.wrap"(%[[INPUT]]) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 3 : i64}> : (tensor<10x5xf32>) -> tensor<14x5xf32>
  // CHECK-NEXT: return %[[PRIMAL]], %[[ZERO]] : tensor<14x5xf32>, tensor<14x5xf32>
  func.func private @fwd_const(%input: tensor<10x5xf32>) -> (tensor<14x5xf32>, tensor<14x5xf32>) {
    %res:2 = enzyme.fwddiff @wrap(%input) <{
      activity = [#enzyme.activity<enzyme_const>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (tensor<10x5xf32>) -> (tensor<14x5xf32>, tensor<14x5xf32>)
    return %res#0, %res#1 : tensor<14x5xf32>, tensor<14x5xf32>
  }

  func.func private @wrap_dim1_lhs_only(%input: tensor<4x6xf32>) -> tensor<4x8xf32> {
    %res = "enzymexla.wrap"(%input) <{
      lhs = 2 : i64,
      rhs = 0 : i64,
      dimension = 1 : i64
    }> : (tensor<4x6xf32>) -> tensor<4x8xf32>
    return %res : tensor<4x8xf32>
  }

  // CHECK-LABEL: func.func private @diffewrap_dim1_lhs_only(
  // CHECK-SAME: %[[INPUT:.+]]: tensor<4x6xf32>, %[[DRET:.+]]: tensor<4x8xf32>) -> tensor<4x6xf32>
  // CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[LHS_SLICE:.+]] = stablehlo.slice %[[DRET]] [0:4, 0:2] : (tensor<4x8xf32>) -> tensor<4x2xf32>
  // CHECK-NEXT: %[[LHS_PAD:.+]] = stablehlo.pad %[[LHS_SLICE]], %[[ZERO]], low = [0, 4], high = [0, 0], interior = [0, 0] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4x6xf32>
  // CHECK-NEXT: %[[RHS_SLICE:.+]] = stablehlo.slice %[[DRET]] [0:4, 8:8] : (tensor<4x8xf32>) -> tensor<4x0xf32>
  // CHECK-NEXT: %[[RHS_PAD:.+]] = stablehlo.pad %[[RHS_SLICE]], %[[ZERO]], low = [0, 0], high = [0, 6], interior = [0, 0] : (tensor<4x0xf32>, tensor<f32>) -> tensor<4x6xf32>
  // CHECK-NEXT: %[[HALOS:.+]] = stablehlo.add %[[LHS_PAD]], %[[RHS_PAD]] : tensor<4x6xf32>
  // CHECK-NEXT: %[[MID:.+]] = stablehlo.slice %[[DRET]] [0:4, 2:8] : (tensor<4x8xf32>) -> tensor<4x6xf32>
  // CHECK-NEXT: %[[SUM:.+]] = stablehlo.add %[[HALOS]], %[[MID]] : tensor<4x6xf32>
  // CHECK-NEXT: return %[[SUM]] : tensor<4x6xf32>
  func.func private @rev_lhs_only(%input: tensor<4x6xf32>, %dret: tensor<4x8xf32>) -> tensor<4x6xf32> {
    %res = enzyme.autodiff @wrap_dim1_lhs_only(%input, %dret) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<4x6xf32>, tensor<4x8xf32>) -> tensor<4x6xf32>
    return %res : tensor<4x6xf32>
  }

  func.func private @wrap_dyn(%input: tensor<?x5xf32>) -> tensor<?x5xf32> {
    %res = "enzymexla.wrap"(%input) <{
      lhs = 1 : i64,
      rhs = 3 : i64,
      dimension = 0 : i64
    }> : (tensor<?x5xf32>) -> tensor<?x5xf32>
    return %res : tensor<?x5xf32>
  }

  // CHECK-LABEL: func.func private @fwddiffewrap_dyn(
  // CHECK-SAME: %[[INPUT:.+]]: tensor<?x5xf32>, %[[DINPUT:.+]]: tensor<?x5xf32>) -> (tensor<?x5xf32>, tensor<?x5xf32>)
  // CHECK-NEXT: %[[TANGENT:.+]] = "enzymexla.wrap"(%[[DINPUT]]) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 3 : i64}> : (tensor<?x5xf32>) -> tensor<?x5xf32>
  // CHECK-NEXT: %[[PRIMAL:.+]] = "enzymexla.wrap"(%[[INPUT]]) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 3 : i64}> : (tensor<?x5xf32>) -> tensor<?x5xf32>
  // CHECK-NEXT: return %[[PRIMAL]], %[[TANGENT]] : tensor<?x5xf32>, tensor<?x5xf32>
  func.func private @fwd_dyn(%input: tensor<?x5xf32>, %dinput: tensor<?x5xf32>) -> (tensor<?x5xf32>, tensor<?x5xf32>) {
    %res:2 = enzyme.fwddiff @wrap_dyn(%input, %dinput) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (tensor<?x5xf32>, tensor<?x5xf32>) -> (tensor<?x5xf32>, tensor<?x5xf32>)
    return %res#0, %res#1 : tensor<?x5xf32>, tensor<?x5xf32>
  }

  // Differentiated by `@main` under `stablehlo-translate --interpret`. Each row
  // [a, b, c] wraps to [c, a, b, c, a, b].
  func.func private @wrap_f64(%input: tensor<2x3xf64>) -> tensor<2x6xf64> {
    %res = "enzymexla.wrap"(%input) <{
      lhs = 1 : i64,
      rhs = 2 : i64,
      dimension = 1 : i64
    }> : (tensor<2x3xf64>) -> tensor<2x6xf64>
    return %res : tensor<2x6xf64>
  }

  func.func @main() {
    %input = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf64>

    // The tangent of the result is the wrap of the input tangent.
    %dinput = stablehlo.constant dense<[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]> : tensor<2x3xf64>
    %fwd = enzyme.fwddiff @wrap_f64(%input, %dinput) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<2x6xf64>
    check.expect_eq_const %fwd, dense<[[30.0, 10.0, 20.0, 30.0, 10.0, 20.0], [60.0, 40.0, 50.0, 60.0, 40.0, 50.0]]> : tensor<2x6xf64>

    // The adjoint of an input element is the sum of the adjoints of its copies.
    %dret = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]]> : tensor<2x6xf64>
    %rev = enzyme.autodiff @wrap_f64(%input, %dret) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<2x3xf64>, tensor<2x6xf64>) -> tensor<2x3xf64>
    check.expect_eq_const %rev, dense<[[7.0, 9.0, 5.0], [19.0, 21.0, 17.0]]> : tensor<2x3xf64>

    return
  }
}
