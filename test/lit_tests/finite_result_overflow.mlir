// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s
// RUN: stablehlo-translate %s --interpret --allow-unregistered-dialect
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

// Keep inputs dynamic so constant folding cannot hide the analysis result.
// sin(100i) overflows complex<f32>; subtracting its magnitude from itself is NaN.
// CHECK-LABEL: func.func private @complex_sine(
// CHECK: %[[MAG:.+]] = stablehlo.abs
// CHECK: %[[DIFF:.+]] = stablehlo.subtract %[[MAG]], %[[MAG]]
// CHECK: return %[[DIFF]]
func.func private @complex_sine(%z: tensor<2xcomplex<f32>>) -> tensor<2xf32> {
  %s = stablehlo.sine %z : tensor<2xcomplex<f32>>
  %m = stablehlo.abs %s : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  %d = stablehlo.subtract %m, %m : tensor<2xf32>
  return %d : tensor<2xf32>
}

// The real sine is never infinite, but sin(NaN) is NaN.
// CHECK-LABEL: func.func private @float_sine(
// CHECK: stablehlo.subtract
func.func private @float_sine(%x: tensor<2xf32>) -> tensor<2xf32> {
  %s = stablehlo.sine %x : tensor<2xf32>
  %d = stablehlo.subtract %s, %s : tensor<2xf32>
  return %d : tensor<2xf32>
}

// Every i32 fits in the range of f32, even when the conversion rounds.
// CHECK-LABEL: func.func private @integer_sine(
// CHECK-NEXT: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// CHECK-NEXT: return %[[ZERO]]
func.func private @integer_sine(%n: tensor<2xi32>) -> tensor<2xf32> {
  %x = stablehlo.convert %n : (tensor<2xi32>) -> tensor<2xf32>
  %s = stablehlo.sine %x : tensor<2xf32>
  %d = stablehlo.subtract %s, %s : tensor<2xf32>
  return %d : tensor<2xf32>
}

// No add/sub involved: exp(100) * 0 must not become zero.
// CHECK-LABEL: func.func private @exp_zero(
// CHECK: stablehlo.multiply
func.func private @exp_zero(%n: tensor<2xi32>) -> tensor<2xf32> {
  %x = stablehlo.convert %n : (tensor<2xi32>) -> tensor<2xf32>
  %e = stablehlo.exponential %x : tensor<2xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<2xf32>
  %p = stablehlo.multiply %e, %zero : tensor<2xf32>
  return %p : tensor<2xf32>
}

func.func @main() {
  %z = stablehlo.constant dense<[(0.0, 1.0), (0.0, 100.0)]> : tensor<2xcomplex<f32>>
  %x = stablehlo.constant dense<[1.0, 0x7FC00000]> : tensor<2xf32>
  %n = stablehlo.constant dense<[1, 100]> : tensor<2xi32>
  %zero = stablehlo.constant dense<0.0> : tensor<2xf32>
  %mask = stablehlo.constant dense<[false, true]> : tensor<2xi1>
  %a = func.call @complex_sine(%z) : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  %b = func.call @float_sine(%x) : (tensor<2xf32>) -> tensor<2xf32>
  %c = func.call @integer_sine(%n) : (tensor<2xi32>) -> tensor<2xf32>
  %d = func.call @exp_zero(%n) : (tensor<2xi32>) -> tensor<2xf32>
  // Use unordered self-comparison to check NaNs without relying on a payload.
  %an = stablehlo.compare NE, %a, %a, FLOAT : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
  %bn = stablehlo.compare NE, %b, %b, FLOAT : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
  %dn = stablehlo.compare NE, %d, %d, FLOAT : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
  "check.expect_eq"(%an, %mask) : (tensor<2xi1>, tensor<2xi1>) -> ()
  "check.expect_eq"(%bn, %mask) : (tensor<2xi1>, tensor<2xi1>) -> ()
  "check.expect_eq"(%c, %zero) : (tensor<2xf32>, tensor<2xf32>) -> ()
  "check.expect_eq"(%dn, %mask) : (tensor<2xi1>, tensor<2xi1>) -> ()

  // The full pipeline must not turn (x*c) - (x*c) into (x - x)*c.
  %true = stablehlo.constant dense<true> : tensor<i1>
  %sum, %diff, %prod, %exp, %half = func.call @finite_inputs(%true) : (tensor<i1>) -> (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>, tensor<f16>)
  %pn = stablehlo.compare NE, %prod, %prod, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
  "check.expect_eq"(%pn, %true) : (tensor<i1>, tensor<i1>) -> ()
  return
}

// CHECK-LABEL: func.func @complex_cosine(
// CHECK: stablehlo.cosine {{.*}}enzymexla.finite = [#enzymexla.guaranteed<NOTGUARANTEED>]
// CHECK: stablehlo.subtract
func.func @complex_cosine(%z: tensor<complex<f32>>) -> tensor<complex<f32>> {
  %c = stablehlo.cosine %z : tensor<complex<f32>>
  %d = stablehlo.subtract %c, %c : tensor<complex<f32>>
  return %d : tensor<complex<f32>>
}

// The same non-NaN input can overflow f16 but not f32. Only the first
// self-subtraction must survive; widening the f32 to f64 is safe.
// CHECK-LABEL: func.func @convert_range(
// CHECK: %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK: %[[DIFF:.+]] = stablehlo.subtract
// CHECK: return %[[DIFF]], %[[ZERO]]
func.func @convert_range(%n: tensor<i32>) -> (tensor<f16>, tensor<f64>) {
  %narrow = stablehlo.convert %n : (tensor<i32>) -> tensor<f16>
  %a = stablehlo.subtract %narrow, %narrow : tensor<f16>
  %single = stablehlo.convert %n : (tensor<i32>) -> tensor<f32>
  %wide = stablehlo.convert %single : (tensor<f32>) -> tensor<f64>
  %b = stablehlo.subtract %wide, %wide : tensor<f64>
  return %a, %b : tensor<f16>, tensor<f64>
}

// A single non-infinite operand is enough when both are known not to be NaN.
// CHECK-LABEL: func.func @one_finite(
// CHECK-NEXT: %[[TRUE:.+]] = stablehlo.constant dense<true>
// CHECK-NEXT: return %[[TRUE]]
func.func @one_finite(%n: tensor<i32>) -> tensor<i1> {
  %x = stablehlo.convert %n : (tensor<i32>) -> tensor<f32>
  %e = stablehlo.exponential %x : tensor<f32>
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %sum = stablehlo.add %e, %one : tensor<f32>
  %same = stablehlo.compare EQ, %sum, %sum, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %same : tensor<i1>
}

// Finite inputs alone cannot prove that arithmetic or a narrower float fits.
// CHECK-LABEL: func.func private @finite_inputs(
// CHECK-COUNT-5: stablehlo.subtract %[[V:[^,]+]], %[[V]]
func.func private @finite_inputs(%pred: tensor<i1>) -> (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>, tensor<f16>) {
  %one = stablehlo.constant dense<1.0> : tensor<f32>
  %big = stablehlo.constant dense<3.0e38> : tensor<f32>
  %neg = stablehlo.constant dense<-3.0e38> : tensor<f32>
  %x = stablehlo.select %pred, %big, %one : tensor<i1>, tensor<f32>
  %sum = stablehlo.add %x, %big : tensor<f32>
  %diff = stablehlo.subtract %x, %neg : tensor<f32>
  %prod = stablehlo.multiply %x, %big : tensor<f32>
  %exp = stablehlo.exp2 %x : tensor<f32>
  %narrow = stablehlo.convert %x : (tensor<f32>) -> tensor<f16>
  %a = stablehlo.subtract %sum, %sum : tensor<f32>
  %b = stablehlo.subtract %diff, %diff : tensor<f32>
  %c = stablehlo.subtract %prod, %prod : tensor<f32>
  %d = stablehlo.subtract %exp, %exp : tensor<f32>
  %e = stablehlo.subtract %narrow, %narrow : tensor<f16>
  return %a, %b, %c, %d, %e : tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>, tensor<f16>
}
