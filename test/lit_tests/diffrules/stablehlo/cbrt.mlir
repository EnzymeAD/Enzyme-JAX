// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=cbrt outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=cbrt outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

func.func @cbrt(%x : tensor<2xf32>) -> tensor<2xf32> {
  %y = stablehlo.cbrt %x : (tensor<2xf32>) -> tensor<2xf32>
  func.return %y : tensor<2xf32>
}

// FORWARD-LABEL: func.func @cbrt(
// FORWARD-DAG: %[[THREE:[a-z0-9_]+]] = stablehlo.constant dense<3.000000e+00> : tensor<2xf32>
// FORWARD-DAG: %[[ZERO:[a-z0-9_]+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// FORWARD: %[[ISZERO:[0-9]+]] = stablehlo.compare {{.*}}EQ, %arg0, %[[ZERO]]
// FORWARD: %[[CBRT:[0-9]+]] = stablehlo.cbrt %arg0
// FORWARD: %[[SQ:[0-9]+]] = stablehlo.multiply %[[CBRT]], %[[CBRT]]
// FORWARD: %[[DEN:[0-9]+]] = stablehlo.multiply %[[THREE]], %[[SQ]]
// FORWARD: %[[DIV:[0-9]+]] = stablehlo.divide %arg1, %[[DEN]]
// FORWARD: %[[RES:[0-9]+]] = stablehlo.select %[[ISZERO]], %[[ZERO]], %[[DIV]]
// FORWARD: return %[[CBRT]], %[[RES]]

// REVERSE-LABEL: func.func @cbrt(
// REVERSE-DAG: %[[THREE:[a-z0-9_]+]] = stablehlo.constant dense<3.000000e+00> : tensor<2xf32>
// REVERSE-DAG: %[[ZERO:[a-z0-9_]+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// REVERSE: %[[ISZERO:[0-9]+]] = stablehlo.compare {{.*}}EQ, %arg0, %[[ZERO]]
// REVERSE: %[[CBRT:[0-9]+]] = stablehlo.cbrt %arg0
// REVERSE: %[[SQ:[0-9]+]] = stablehlo.multiply %[[CBRT]], %[[CBRT]]
// REVERSE: %[[DEN:[0-9]+]] = stablehlo.multiply %[[THREE]], %[[SQ]]
// REVERSE: %[[DIV:[0-9]+]] = stablehlo.divide %arg1, %[[DEN]]
// REVERSE: %[[RES:[0-9]+]] = stablehlo.select %[[ISZERO]], %[[ZERO]], %[[DIV]]
// REVERSE: return %[[RES]]

// Exercise both signs. cbrt is real and smooth for x < 0 (cbrt(-8) = -2), so the
// true gradient 1/(3*cbrt(x)^2) is a finite real with the same magnitude as on
// the positives. The old pow(x,-2/3) rule returned NaN on negatives. See issue #2571.
func.func @main() {
  %dx = stablehlo.constant dense<1.0> : tensor<2xf32>

  // Positive inputs: unchanged from the pre-fix behavior.
  %xp = stablehlo.constant dense<[8.0, 27.0]> : tensor<2xf32>
  %outp = stablehlo.constant dense<[2.0, 3.0]> : tensor<2xf32>
  %expectedp = stablehlo.constant dense<[0.083333336, 0.037037037]> : tensor<2xf32>

  %fwdp:2 = enzyme.fwddiff @cbrt(%xp, %dx) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %fwdp#0, %outp : tensor<2xf32>
  check.expect_almost_eq %fwdp#1, %expectedp : tensor<2xf32>

  %revp:2 = enzyme.autodiff @cbrt(%xp, %dx) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %revp#0, %outp : tensor<2xf32>
  check.expect_almost_eq %revp#1, %expectedp : tensor<2xf32>

  // Negative inputs: the regression this PR fixes. Same gradient magnitude.
  %xn = stablehlo.constant dense<[-8.0, -27.0]> : tensor<2xf32>
  %outn = stablehlo.constant dense<[-2.0, -3.0]> : tensor<2xf32>
  %expectedn = stablehlo.constant dense<[0.083333336, 0.037037037]> : tensor<2xf32>

  %fwdn:2 = enzyme.fwddiff @cbrt(%xn, %dx) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %fwdn#0, %outn : tensor<2xf32>
  check.expect_almost_eq %fwdn#1, %expectedn : tensor<2xf32>

  %revn:2 = enzyme.autodiff @cbrt(%xn, %dx) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %revn#0, %outn : tensor<2xf32>
  check.expect_almost_eq %revn#1, %expectedn : tensor<2xf32>

  // Zero input: the true derivative is infinite. Like sqrt, the rule returns 0
  // instead of inf, which would turn into NaN once multiplied by a zero cotangent.
  %xz = stablehlo.constant dense<[0.0, -0.0]> : tensor<2xf32>
  %outz = stablehlo.constant dense<[0.0, -0.0]> : tensor<2xf32>
  %expectedz = stablehlo.constant dense<[0.0, 0.0]> : tensor<2xf32>

  %fwdz:2 = enzyme.fwddiff @cbrt(%xz, %dx) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %fwdz#0, %outz : tensor<2xf32>
  check.expect_almost_eq %fwdz#1, %expectedz : tensor<2xf32>

  %revz:2 = enzyme.autodiff @cbrt(%xz, %dx) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %revz#0, %outz : tensor<2xf32>
  check.expect_almost_eq %revz#1, %expectedz : tensor<2xf32>

  func.return
}
