// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=abs outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=abs outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse --verify-each=0 | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=abs_complex outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD-COMPLEX
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=abs_complex outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse --verify-each=0 | FileCheck %s --check-prefix=REVERSE-COMPLEX
// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --chlo-legalize-to-stablehlo --enzyme-hlo-opt --verify-each=0 | stablehlo-translate - --interpret --allow-unregistered-dialect

func.func @abs(%arg0 : tensor<2xf32>) -> tensor<2xf32> {
  %0 = stablehlo.abs %arg0 : (tensor<2xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// FORWARD:  func.func @abs(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
// FORWARD-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// FORWARD-NEXT:    %0 = stablehlo.compare GE, %arg0, %cst {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
// FORWARD-NEXT:    %1 = stablehlo.negate %arg1 : tensor<2xf32>
// FORWARD-NEXT:    %2 = stablehlo.select %0, %arg1, %1 : tensor<2xi1>, tensor<2xf32>
// FORWARD-NEXT:    %3 = stablehlo.abs %arg0 : tensor<2xf32>
// FORWARD-NEXT:    return %3, %2 : tensor<2xf32>, tensor<2xf32>
// FORWARD-NEXT:  }

// REVERSE:  func.func @abs(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xf32> {
// REVERSE-NEXT:    %cst = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// REVERSE-NEXT:    %0 = stablehlo.compare GE, %arg0, %cst {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
// REVERSE-NEXT:    %1 = stablehlo.negate %arg1 : tensor<2xf32>
// REVERSE-NEXT:    %2 = stablehlo.select %0, %arg1, %1 : tensor<2xi1>, tensor<2xf32>
// REVERSE-NEXT:    return %2 : tensor<2xf32>
// REVERSE-NEXT:  }

func.func @abs_complex(%arg0 : tensor<2xcomplex<f32>>) -> tensor<2xf32> {
  %0 = stablehlo.abs %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// FORWARD-COMPLEX:  func.func @abs_complex(%arg0: tensor<2xcomplex<f32>>, %arg1: tensor<2xcomplex<f32>>) -> (tensor<2xf32>, tensor<2xf32>) {
// FORWARD-COMPLEX-NEXT:    %cst = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
// FORWARD-COMPLEX-NEXT:    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// FORWARD-COMPLEX-NEXT:    %0 = stablehlo.abs %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
// FORWARD-COMPLEX-NEXT:    %1 = stablehlo.compare  EQ, %arg0, %cst : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> tensor<2xi1>
// FORWARD-COMPLEX-NEXT:    %2 = chlo.conj %arg0 : tensor<2xcomplex<f32>> -> tensor<2xcomplex<f32>>
// FORWARD-COMPLEX-NEXT:    %3 = stablehlo.multiply %arg1, %2 {enzymexla.complex_is_purely_imaginary = [#enzymexla.guaranteed<NOTGUARANTEED>]} : tensor<2xcomplex<f32>>
// FORWARD-COMPLEX-NEXT:    %4 = stablehlo.real %3 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
// FORWARD-COMPLEX-NEXT:    %5 = stablehlo.divide %4, %0 : tensor<2xf32>
// FORWARD-COMPLEX-NEXT:    %6 = stablehlo.select %1, %cst_0, %5 : tensor<2xi1>, tensor<2xf32>
// FORWARD-COMPLEX-NEXT:    return %0, %6 : tensor<2xf32>, tensor<2xf32>
// FORWARD-COMPLEX-NEXT:  }

// REVERSE-COMPLEX:  func.func @abs_complex(%arg0: tensor<2xcomplex<f32>>, %arg1: tensor<2xf32>) -> tensor<2xcomplex<f32>> {
// REVERSE-COMPLEX-NEXT:    %cst = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
// REVERSE-COMPLEX-NEXT:    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %0 = stablehlo.abs %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %1 = stablehlo.compare  EQ, %arg0, %cst : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> tensor<2xi1>
// REVERSE-COMPLEX-NEXT:    %2 = stablehlo.real %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %3 = stablehlo.divide %2, %0 : tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %4 = stablehlo.select %1, %cst_0, %3 : tensor<2xi1>, tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %5 = stablehlo.multiply %arg1, %4 : tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %6 = stablehlo.imag %arg0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %7 = stablehlo.divide %6, %0 : tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %8 = stablehlo.select %1, %cst_0, %7 : tensor<2xi1>, tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %9 = stablehlo.multiply %arg1, %8 : tensor<2xf32>
// REVERSE-COMPLEX-NEXT:    %10 = stablehlo.complex %5, %9 : tensor<2xcomplex<f32>>
// REVERSE-COMPLEX-NEXT:    return %10 : tensor<2xcomplex<f32>>
// REVERSE-COMPLEX-NEXT:  }

func.func @main() {
  // real
  %input = stablehlo.constant dense<[-1.0, 2.0]> : tensor<2xf32>
  %output = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %expected = stablehlo.constant dense<[-1.0, 1.0]> : tensor<2xf32>

  %dinput = stablehlo.constant dense<1.0> : tensor<2xf32>

  %fwd:2 = enzyme.fwddiff @abs(%input, %dinput) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %fwd#0, %output : tensor<2xf32>
  check.expect_almost_eq %fwd#1, %expected : tensor<2xf32>

  %rev:2 = enzyme.autodiff @abs(%input, %dinput) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %rev#0, %output : tensor<2xf32>
  check.expect_almost_eq %rev#1, %expected : tensor<2xf32>

  // complex
  %cinput = stablehlo.constant dense<[(-1.0, 0.0), (3.0, -4.0)]> : tensor<2xcomplex<f32>>
  %coutput = stablehlo.constant dense<[1.0, 5.0]> : tensor<2xf32>

  %dcinput = stablehlo.constant dense<(1.0, 0.0)> : tensor<2xcomplex<f32>>
  %dcinput_imag = stablehlo.constant dense<(0.0, 1.0)> : tensor<2xcomplex<f32>>

  %cfwd_real:2 = enzyme.fwddiff @abs_complex(%cinput, %dcinput) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %cfwd_real#0, %coutput : tensor<2xf32>
  check.expect_almost_eq_const %cfwd_real#1, dense <[-1.0, 0.6]> : tensor<2xf32>

  %cfwd_imag:2 = enzyme.fwddiff @abs_complex(%cinput, %dcinput_imag) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq %cfwd_imag#0, %coutput : tensor<2xf32>
  check.expect_almost_eq_const %cfwd_imag#1, dense <[0.0, -0.8]> : tensor<2xf32>

  %crev:2 = enzyme.autodiff @abs_complex(%cinput, %dinput) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2xcomplex<f32>>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xcomplex<f32>>)

  check.expect_almost_eq %crev#0, %coutput : tensor<2xf32>
  check.expect_almost_eq_const %crev#1, dense <[(-1.0, 0.0), (0.6, -0.8)]> : tensor<2xcomplex<f32>>

  // complex zero: the derivative is 0
  %czero = stablehlo.constant dense<(0.0, 0.0)> : tensor<2xcomplex<f32>>

  %zfwd:2 = enzyme.fwddiff @abs_complex(%czero, %dcinput) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<2xcomplex<f32>>, tensor<2xcomplex<f32>>) -> (tensor<2xf32>, tensor<2xf32>)

  check.expect_almost_eq_const %zfwd#0, dense <[0.0, 0.0]> : tensor<2xf32>
  check.expect_almost_eq_const %zfwd#1, dense <[0.0, 0.0]> : tensor<2xf32>

  %zrev:2 = enzyme.autodiff @abs_complex(%czero, %dinput) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2xcomplex<f32>>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xcomplex<f32>>)

  check.expect_almost_eq_const %zrev#0, dense <[0.0, 0.0]> : tensor<2xf32>
  check.expect_almost_eq_const %zrev#1, dense <[(0.0, 0.0), (0.0, 0.0)]> : tensor<2xcomplex<f32>>

  func.return
}
