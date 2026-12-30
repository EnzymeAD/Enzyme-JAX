// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=power outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=power outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

func.func @power(%a : tensor<5xf32>, %b : tensor<5xf32>) -> tensor<5xf32> {
  %c = stablehlo.power %a, %b : (tensor<5xf32>, tensor<5xf32>) -> tensor<5xf32>
  func.return %c : tensor<5xf32>
}

// FORWARD-LABEL: func.func @power(
// FORWARD-DAG: %[[ZERO:[a-z0-9_]+]] = stablehlo.constant dense<0.000000e+00> : tensor<5xf32>
// FORWARD-DAG: %[[ONE:[a-z0-9_]+]] = stablehlo.constant dense<1.000000e+00> : tensor<5xf32>
// FORWARD-DAG: %[[YZERO:[0-9]+]] = stablehlo.compare {{.*}}EQ, %arg2, %[[ZERO]]
// FORWARD-DAG: %[[XZERO:[0-9]+]] = stablehlo.compare {{.*}}EQ, %arg0, %[[ZERO]]
// FORWARD-DAG: %[[SAFEX:[0-9]+]] = stablehlo.select %[[XZERO]], %[[ONE]], %arg0
// FORWARD-DAG: %[[LOG:[0-9]+]] = stablehlo.log %[[SAFEX]]
// FORWARD-DAG: %[[DX:[0-9]+]] = stablehlo.select %[[YZERO]], %[[ZERO]], %{{[0-9]+}}
// FORWARD: return

// REVERSE-LABEL: func.func @power(
// REVERSE-DAG: %[[ZERO:[a-z0-9_]+]] = stablehlo.constant dense<0.000000e+00> : tensor<5xf32>
// REVERSE-DAG: %[[ONE:[a-z0-9_]+]] = stablehlo.constant dense<1.000000e+00> : tensor<5xf32>
// REVERSE-DAG: %[[YZERO:[0-9]+]] = stablehlo.compare {{.*}}EQ, %arg1, %[[ZERO]]
// REVERSE-DAG: %[[XZERO:[0-9]+]] = stablehlo.compare {{.*}}EQ, %arg0, %[[ZERO]]
// REVERSE-DAG: %[[SAFEX:[0-9]+]] = stablehlo.select %[[XZERO]], %[[ONE]], %arg0
// REVERSE-DAG: %[[LOG:[0-9]+]] = stablehlo.log %[[SAFEX]]
// REVERSE-DAG: %[[DX:[0-9]+]] = stablehlo.select %[[YZERO]], %[[ZERO]], %{{[0-9]+}}
// REVERSE: return %[[DX]], %{{[0-9]+}}

func.func @main() {
  %a = stablehlo.constant dense<[2.0, 3.0, 4.0, 6.0, 10.0]> : tensor<5xf32>
  %b = stablehlo.constant dense<[2.0, 1.0, 0.5, 0.0, -1.0]> : tensor<5xf32>
  %output = stablehlo.constant dense<[4.0, 3.0, 2.0, 1.0, 0.1]> : tensor<5xf32>

  %expected_da = stablehlo.constant dense<[4.0, 1.0, 0.25, 0.0, -0.01]> : tensor<5xf32>
  %expected_db = stablehlo.constant dense<[2.772588722239978, 3.2958368660043305, 2.7725887222398486, 1.791759469228088, 0.23025850929943448]> : tensor<5xf32>

  %done = stablehlo.constant dense<1.0> : tensor<5xf32>
  %dzero = stablehlo.constant dense<0.0> : tensor<5xf32>

  %fwd_a:2 = enzyme.fwddiff @power(%a, %done, %b, %dzero) <{
    activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<5xf32>)

  check.expect_almost_eq %fwd_a#0, %output : tensor<5xf32>
  check.expect_almost_eq %fwd_a#1, %expected_da : tensor<5xf32>

  %fwd_b:2 = enzyme.fwddiff @power(%a, %dzero, %b, %done) <{
    activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<5xf32>)

  check.expect_almost_eq %fwd_b#0, %output : tensor<5xf32>
  check.expect_almost_eq %fwd_b#1, %expected_db : tensor<5xf32>

  %rev:3 = enzyme.autodiff @power(%a, %b, %done) <{
    activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>)

  check.expect_almost_eq %rev#0, %output : tensor<5xf32>
  check.expect_almost_eq %rev#1, %expected_da : tensor<5xf32>
  check.expect_almost_eq %rev#2, %expected_db : tensor<5xf32>

  // Zero base or zero exponent, where the unguarded rules give 0 * inf = NaN in
  // d/da (a = 0, b = 0) and 0 * -inf = NaN in d/db (a = 0).
  %a0 = stablehlo.constant dense<[0.0, 0.0, 0.0, 0.0, 2.0]> : tensor<5xf32>
  %b0 = stablehlo.constant dense<[2.0, 1.0, 3.0, 0.0, 0.0]> : tensor<5xf32>
  %output0 = stablehlo.constant dense<[0.0, 0.0, 0.0, 1.0, 1.0]> : tensor<5xf32>

  %expected_da0 = stablehlo.constant dense<[0.0, 1.0, 0.0, 0.0, 0.0]> : tensor<5xf32>
  %expected_db0 = stablehlo.constant dense<[0.0, 0.0, 0.0, 0.0, 0.6931472]> : tensor<5xf32>

  %fwd_a0:2 = enzyme.fwddiff @power(%a0, %done, %b0, %dzero) <{
    activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<5xf32>)

  check.expect_almost_eq %fwd_a0#0, %output0 : tensor<5xf32>
  check.expect_almost_eq %fwd_a0#1, %expected_da0 : tensor<5xf32>

  %fwd_b0:2 = enzyme.fwddiff @power(%a0, %dzero, %b0, %done) <{
    activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<5xf32>)

  check.expect_almost_eq %fwd_b0#0, %output0 : tensor<5xf32>
  check.expect_almost_eq %fwd_b0#1, %expected_db0 : tensor<5xf32>

  %rev0:3 = enzyme.autodiff @power(%a0, %b0, %done) <{
    activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<5xf32>, tensor<5xf32>)

  check.expect_almost_eq %rev0#0, %output0 : tensor<5xf32>
  check.expect_almost_eq %rev0#1, %expected_da0 : tensor<5xf32>
  check.expect_almost_eq %rev0#2, %expected_db0 : tensor<5xf32>

  func.return
}
