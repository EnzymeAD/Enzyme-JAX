// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s --check-prefixes=CHECK,NAN
// RUN: enzymexlamlir-opt --enzyme-hlo-opt=no_nan=true %s | FileCheck %s --check-prefixes=CHECK,NONAN,NONANOPT
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=common_compare_expression_rewrite(0)" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefixes=CHECK,NAN
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=common_compare_expression_rewrite(1)" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefixes=CHECK,NONAN,NONANTD

func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>, %arg3: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
  %0 = stablehlo.compare  GE, %arg0, %arg2 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %1 = stablehlo.select %0, %arg1, %arg3 : tensor<i1>, tensor<f32>
  %2 = stablehlo.select %0, %arg0, %arg2 : tensor<i1>, tensor<f32>
  %3 = stablehlo.compare  LT, %arg0, %arg2 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %4 = stablehlo.select %3, %arg3, %arg1 : tensor<i1>, tensor<f32>
  %5 = stablehlo.maximum %arg0, %arg2 : tensor<f32>
  return %4, %5 : tensor<f32>, tensor<f32>
}

// NAN:  func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>, %arg3: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
// NAN-NEXT:    %0 = stablehlo.compare LT, %arg0, %arg2 {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NAN-NEXT:    %1 = stablehlo.select %0, %arg3, %arg1 : tensor<i1>, tensor<f32>
// NAN-NEXT:    %2 = stablehlo.maximum %arg0, %arg2 : tensor<f32>
// NAN-NEXT:    return %1, %2 : tensor<f32>, tensor<f32>
// NAN-NEXT:  }

// NONANOPT:  func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>, %arg3: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
// NONANOPT-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg2 : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NONANOPT-NEXT:    %1 = stablehlo.select %0, %arg1, %arg3 : tensor<i1>, tensor<f32>
// NONANOPT-NEXT:    %2 = stablehlo.maximum %arg0, %arg2 : tensor<f32>
// NONANOPT-NEXT:    return %1, %2 : tensor<f32>, tensor<f32>
// NONANOPT-NEXT:  }

// NONANTD:  func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>, %arg3: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
// NONANTD-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg2 : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NONANTD-NEXT:    %1 = stablehlo.not %0 : tensor<i1>
// NONANTD-NEXT:    %2 = stablehlo.select %1, %arg3, %arg1 : tensor<i1>, tensor<f32>
// NONANTD-NEXT:    %3 = stablehlo.maximum %arg0, %arg2 : tensor<f32>
// NONANTD-NEXT:    return %2, %3 : tensor<f32>, tensor<f32>
// NONANTD-NEXT:  }

func.func @totalorder(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
  %0 = stablehlo.compare  GE, %arg0, %arg1, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %1 = stablehlo.compare  LT, %arg0, %arg1, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %0, %1 : tensor<i1>, tensor<i1>
}

// CHECK:  func.func @totalorder(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
// CHECK-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
// CHECK-NEXT:    %1 = stablehlo.not %0 : tensor<i1>
// CHECK-NEXT:    return %0, %1 : tensor<i1>, tensor<i1>
// CHECK-NEXT:  }

func.func @eqne(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
  %0 = stablehlo.compare  EQ, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %1 = stablehlo.compare  NE, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %0, %1 : tensor<i1>, tensor<i1>
}

// CHECK:  func.func @eqne(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
// CHECK-NEXT:    %0 = stablehlo.compare EQ, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
// CHECK-NEXT:    %1 = stablehlo.not %0 : tensor<i1>
// CHECK-NEXT:    return %0, %1 : tensor<i1>, tensor<i1>
// CHECK-NEXT:  }

func.func @mixed(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
  %0 = stablehlo.compare  GE, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %1 = stablehlo.compare  LT, %arg0, %arg1, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %0, %1 : tensor<i1>, tensor<i1>
}

// NAN:  func.func @mixed(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
// NAN-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1 {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NAN-NEXT:    %1 = stablehlo.compare LT, %arg0, %arg1, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NAN-NEXT:    return %0, %1 : tensor<i1>, tensor<i1>
// NAN-NEXT:  }

// NONAN:  func.func @mixed(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
// NONAN-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NONAN-NEXT:    %1 = stablehlo.compare LT, %arg0, %arg1, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NONAN-NEXT:    return %0, %1 : tensor<i1>, tensor<i1>
// NONAN-NEXT:  }

func.func @explicit_float(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
  %0 = stablehlo.compare  EQ, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %1 = stablehlo.compare  NE, %arg0, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %0, %1 : tensor<i1>, tensor<i1>
}

// CHECK:  func.func @explicit_float(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
// CHECK-NEXT:    %0 = stablehlo.compare EQ, %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
// CHECK-NEXT:    %1 = stablehlo.not %0 : tensor<i1>
// CHECK-NEXT:    return %0, %1 : tensor<i1>, tensor<i1>
// CHECK-NEXT:  }

func.func @weakorder(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
  %0 = stablehlo.compare  GE, %arg0, %arg1, WEAKORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %1 = stablehlo.compare  LT, %arg0, %arg1, WEAKORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %0, %1 : tensor<i1>, tensor<i1>
}

// CHECK:  func.func @weakorder(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
// CHECK-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1, WEAKORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
// CHECK-NEXT:    %1 = stablehlo.not %0 : tensor<i1>
// CHECK-NEXT:    return %0, %1 : tensor<i1>, tensor<i1>
// CHECK-NEXT:  }

func.func @int_signed(%arg0: tensor<i32>, %arg1: tensor<i32>) -> (tensor<i1>, tensor<i1>) {
  %0 = stablehlo.compare  GE, %arg0, %arg1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %1 = stablehlo.compare  LT, %arg0, %arg1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  return %0, %1 : tensor<i1>, tensor<i1>
}

// CHECK:  func.func @int_signed(%arg0: tensor<i32>, %arg1: tensor<i32>) -> (tensor<i1>, tensor<i1>) {
// CHECK-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
// CHECK-NEXT:    %1 = stablehlo.not %0 : tensor<i1>
// CHECK-NEXT:    return %0, %1 : tensor<i1>, tensor<i1>
// CHECK-NEXT:  }

func.func @nonan_operands(%arg0: tensor<i32>, %arg1: tensor<i32>) -> (tensor<i1>, tensor<i1>) {
  %0 = stablehlo.convert %arg0 : (tensor<i32>) -> tensor<f32>
  %1 = stablehlo.convert %arg1 : (tensor<i32>) -> tensor<f32>
  %2 = stablehlo.compare  GE, %0, %1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  %3 = stablehlo.compare  LT, %0, %1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  return %2, %3 : tensor<i1>, tensor<i1>
}

// NAN:  func.func @nonan_operands(%arg0: tensor<i32>, %arg1: tensor<i32>) -> (tensor<i1>, tensor<i1>) {
// NAN-NEXT:    %0 = stablehlo.convert %arg0 {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<i32>) -> tensor<f32>
// NAN-NEXT:    %1 = stablehlo.convert %arg1 {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<i32>) -> tensor<f32>
// NAN-NEXT:    %2 = stablehlo.compare GE, %0, %1 {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NAN-NEXT:    %3 = stablehlo.not %2 : tensor<i1>
// NAN-NEXT:    return %2, %3 : tensor<i1>, tensor<i1>
// NAN-NEXT:  }

// NONAN:  func.func @nonan_operands(%arg0: tensor<i32>, %arg1: tensor<i32>) -> (tensor<i1>, tensor<i1>) {
// NONAN-NEXT:    %0 = stablehlo.convert %arg0 : (tensor<i32>) -> tensor<f32>
// NONAN-NEXT:    %1 = stablehlo.convert %arg1 : (tensor<i32>) -> tensor<f32>
// NONAN-NEXT:    %2 = stablehlo.compare GE, %0, %1 : (tensor<f32>, tensor<f32>) -> tensor<i1>
// NONAN-NEXT:    %3 = stablehlo.not %2 : tensor<i1>
// NONAN-NEXT:    return %2, %3 : tensor<i1>, tensor<i1>
// NONAN-NEXT:  }
