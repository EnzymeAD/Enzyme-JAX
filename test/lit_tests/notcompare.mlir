// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s --check-prefixes=CHECK,NAN,NANOPT
// RUN: enzymexlamlir-opt --enzyme-hlo-opt=no_nan=true %s | FileCheck %s --check-prefixes=CHECK,NONAN
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=not_compare(0)" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefixes=CHECK,NAN,NANTD
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=not_compare(1)" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefixes=CHECK,NONAN

func.func @not_lt(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare LT, %a, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// NAN:  func.func @not_lt(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NAN-NEXT:    %0 = stablehlo.compare LT, %arg0, %arg1, FLOAT {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NAN-NEXT:    %1 = stablehlo.not %0 : tensor<4xi1>
// NAN-NEXT:    return %1 : tensor<4xi1>
// NAN-NEXT:  }

// NONAN:  func.func @not_lt(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NONAN-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NONAN-NEXT:    return %0 : tensor<4xi1>
// NONAN-NEXT:  }

func.func @not_le(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare LE, %a, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// NAN:  func.func @not_le(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NAN-NEXT:    %0 = stablehlo.compare LE, %arg0, %arg1, FLOAT {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NAN-NEXT:    %1 = stablehlo.not %0 : tensor<4xi1>
// NAN-NEXT:    return %1 : tensor<4xi1>
// NAN-NEXT:  }

// NONAN:  func.func @not_le(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NONAN-NEXT:    %0 = stablehlo.compare GT, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NONAN-NEXT:    return %0 : tensor<4xi1>
// NONAN-NEXT:  }

func.func @not_gt(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare GT, %a, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// NAN:  func.func @not_gt(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NAN-NEXT:    %0 = stablehlo.compare GT, %arg0, %arg1, FLOAT {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NAN-NEXT:    %1 = stablehlo.not %0 : tensor<4xi1>
// NAN-NEXT:    return %1 : tensor<4xi1>
// NAN-NEXT:  }

// NONAN:  func.func @not_gt(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NONAN-NEXT:    %0 = stablehlo.compare LE, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NONAN-NEXT:    return %0 : tensor<4xi1>
// NONAN-NEXT:  }

func.func @not_ge(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare GE, %a, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// NAN:  func.func @not_ge(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NAN-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1, FLOAT {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NAN-NEXT:    %1 = stablehlo.not %0 : tensor<4xi1>
// NAN-NEXT:    return %1 : tensor<4xi1>
// NAN-NEXT:  }

// NONAN:  func.func @not_ge(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NONAN-NEXT:    %0 = stablehlo.compare LT, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NONAN-NEXT:    return %0 : tensor<4xi1>
// NONAN-NEXT:  }

func.func @not_lt_notype(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare LT, %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// NAN:  func.func @not_lt_notype(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NAN-NEXT:    %0 = stablehlo.compare LT, %arg0, %arg1 {enzymexla.no_nan = [#enzymexla.guaranteed<NOTGUARANTEED>]} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NAN-NEXT:    %1 = stablehlo.not %0 : tensor<4xi1>
// NAN-NEXT:    return %1 : tensor<4xi1>
// NAN-NEXT:  }

// NONAN:  func.func @not_lt_notype(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// NONAN-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1 : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NONAN-NEXT:    return %0 : tensor<4xi1>
// NONAN-NEXT:  }

func.func @not_eq(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare EQ, %a, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// CHECK:  func.func @not_eq(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// CHECK-NEXT:    %0 = stablehlo.compare NE, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK-NEXT:    return %0 : tensor<4xi1>
// CHECK-NEXT:  }

func.func @not_ne(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare NE, %a, %b, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// CHECK:  func.func @not_ne(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// CHECK-NEXT:    %0 = stablehlo.compare EQ, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK-NEXT:    return %0 : tensor<4xi1>
// CHECK-NEXT:  }

func.func @not_lt_totalorder(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare LT, %a, %b, TOTALORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// CHECK:  func.func @not_lt_totalorder(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// CHECK-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1, TOTALORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK-NEXT:    return %0 : tensor<4xi1>
// CHECK-NEXT:  }

func.func @not_lt_weakorder(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = stablehlo.compare LT, %a, %b, WEAKORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %1 = stablehlo.not %0 : tensor<4xi1>
  return %1 : tensor<4xi1>
}

// CHECK:  func.func @not_lt_weakorder(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xi1> {
// CHECK-NEXT:    %0 = stablehlo.compare GE, %arg0, %arg1, WEAKORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// CHECK-NEXT:    return %0 : tensor<4xi1>
// CHECK-NEXT:  }

func.func @not_lt_nonan_operands(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi1> {
  %0 = stablehlo.convert %a : (tensor<4xi32>) -> tensor<4xf32>
  %1 = stablehlo.convert %b : (tensor<4xi32>) -> tensor<4xf32>
  %2 = stablehlo.compare LT, %0, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %3 = stablehlo.not %2 : tensor<4xi1>
  return %3 : tensor<4xi1>
}

// NANOPT:  func.func @not_lt_nonan_operands(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4xi1> {
// NANOPT-NEXT:    %0 = stablehlo.convert %arg0 {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<4xi32>) -> tensor<4xf32>
// NANOPT-NEXT:    %1 = stablehlo.convert %arg1 {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<4xi32>) -> tensor<4xf32>
// NANOPT-NEXT:    %2 = stablehlo.compare GE, %0, %1, FLOAT {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NANOPT-NEXT:    return %2 : tensor<4xi1>
// NANOPT-NEXT:  }

// NANTD:  func.func @not_lt_nonan_operands(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4xi1> {
// NANTD-NEXT:    %0 = stablehlo.convert %arg0 {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<4xi32>) -> tensor<4xf32>
// NANTD-NEXT:    %1 = stablehlo.convert %arg1 {enzymexla.no_nan = [#enzymexla.guaranteed<GUARANTEED>]} : (tensor<4xi32>) -> tensor<4xf32>
// NANTD-NEXT:    %2 = stablehlo.compare GE, %0, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NANTD-NEXT:    return %2 : tensor<4xi1>
// NANTD-NEXT:  }

// NONAN:  func.func @not_lt_nonan_operands(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4xi1> {
// NONAN-NEXT:    %0 = stablehlo.convert %arg0 : (tensor<4xi32>) -> tensor<4xf32>
// NONAN-NEXT:    %1 = stablehlo.convert %arg1 : (tensor<4xi32>) -> tensor<4xf32>
// NONAN-NEXT:    %2 = stablehlo.compare GE, %0, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// NONAN-NEXT:    return %2 : tensor<4xi1>
// NONAN-NEXT:  }
