// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=binop_const_simplify;divide_divide_simplify" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// DivDivConst must not fold (x / c1) / c2 -> x / (c1 * c2) when c1 * c2
// overflows the integer element type (which can even synthesize divide-by-zero).

func.func @divdiv_i8_divzero(%x: tensor<4xi8>) -> tensor<4xi8> {
  %c16 = stablehlo.constant dense<16> : tensor<4xi8>
  %0 = stablehlo.divide %x, %c16 : tensor<4xi8>
  %1 = stablehlo.divide %0, %c16 : tensor<4xi8>
  return %1 : tensor<4xi8>
}

// CHECK-LABEL: func.func @divdiv_i8_divzero(%arg0: tensor<4xi8>) -> tensor<4xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<16> : tensor<4xi8>
// CHECK-NEXT:    %0 = stablehlo.divide %arg0, %c : tensor<4xi8>
// CHECK-NEXT:    %1 = stablehlo.divide %0, %c : tensor<4xi8>
// CHECK-NEXT:    return %1 : tensor<4xi8>
// CHECK-NEXT:  }

func.func @divdiv_ui2_overflow(%x: tensor<4xui2>) -> tensor<4xui2> {
  %c3 = stablehlo.constant dense<3> : tensor<4xui2>
  %0 = stablehlo.divide %x, %c3 : tensor<4xui2>
  %1 = stablehlo.divide %0, %c3 : tensor<4xui2>
  return %1 : tensor<4xui2>
}

// CHECK-LABEL: func.func @divdiv_ui2_overflow(%arg0: tensor<4xui2>) -> tensor<4xui2> {
// CHECK-NEXT:    %c = stablehlo.constant dense<3> : tensor<4xui2>
// CHECK-NEXT:    %0 = stablehlo.divide %arg0, %c : tensor<4xui2>
// CHECK-NEXT:    %1 = stablehlo.divide %0, %c : tensor<4xui2>
// CHECK-NEXT:    return %1 : tensor<4xui2>
// CHECK-NEXT:  }

func.func @divdiv_i8_min_neg1(%x: tensor<4xi8>) -> tensor<4xi8> {
  %cmin = stablehlo.constant dense<-128> : tensor<4xi8>
  %cn1 = stablehlo.constant dense<-1> : tensor<4xi8>
  %0 = stablehlo.divide %x, %cmin : tensor<4xi8>
  %1 = stablehlo.divide %0, %cn1 : tensor<4xi8>
  return %1 : tensor<4xi8>
}

// CHECK-LABEL: func.func @divdiv_i8_min_neg1(%arg0: tensor<4xi8>) -> tensor<4xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<-128> : tensor<4xi8>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<-1> : tensor<4xi8>
// CHECK-NEXT:    %0 = stablehlo.divide %arg0, %c : tensor<4xi8>
// CHECK-NEXT:    %1 = stablehlo.divide %0, %c_0 : tensor<4xi8>
// CHECK-NEXT:    return %1 : tensor<4xi8>
// CHECK-NEXT:  }

func.func @divdiv_i8_non_splat_overflow(%x: tensor<4xi8>) -> tensor<4xi8> {
  %c1 = stablehlo.constant dense<[2, 16, 2, 2]> : tensor<4xi8>
  %c2 = stablehlo.constant dense<[2, 16, 2, 2]> : tensor<4xi8>
  %0 = stablehlo.divide %x, %c1 : tensor<4xi8>
  %1 = stablehlo.divide %0, %c2 : tensor<4xi8>
  return %1 : tensor<4xi8>
}

// CHECK-LABEL: func.func @divdiv_i8_non_splat_overflow(%arg0: tensor<4xi8>) -> tensor<4xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<[2, 16, 2, 2]> : tensor<4xi8>
// CHECK-NEXT:    %0 = stablehlo.divide %arg0, %c : tensor<4xi8>
// CHECK-NEXT:    %1 = stablehlo.divide %0, %c : tensor<4xi8>
// CHECK-NEXT:    return %1 : tensor<4xi8>
// CHECK-NEXT:  }

// When c1 * c2 fits without overflowing, DivDivConst still reassociates.
func.func @divdiv_i8_safe(%x: tensor<4xi8>) -> tensor<4xi8> {
  %c3 = stablehlo.constant dense<3> : tensor<4xi8>
  %c4 = stablehlo.constant dense<4> : tensor<4xi8>
  %0 = stablehlo.divide %x, %c3 : tensor<4xi8>
  %1 = stablehlo.divide %0, %c4 : tensor<4xi8>
  return %1 : tensor<4xi8>
}

// CHECK-LABEL: func.func @divdiv_i8_safe(%arg0: tensor<4xi8>) -> tensor<4xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<3> : tensor<4xi8>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<4> : tensor<4xi8>
// CHECK-NEXT:    %0 = stablehlo.multiply %c, %c_0 : tensor<4xi8>
// CHECK-NEXT:    %1 = stablehlo.divide %arg0, %0 : tensor<4xi8>
// CHECK-NEXT:    return %1 : tensor<4xi8>
// CHECK-NEXT:  }

func.func @divdiv_ui4_safe(%x: tensor<4xui4>) -> tensor<4xui4> {
  %c3 = stablehlo.constant dense<3> : tensor<4xui4>
  %c5 = stablehlo.constant dense<5> : tensor<4xui4>
  %0 = stablehlo.divide %x, %c3 : tensor<4xui4>
  %1 = stablehlo.divide %0, %c5 : tensor<4xui4>
  return %1 : tensor<4xui4>
}

// CHECK-LABEL: func.func @divdiv_ui4_safe(%arg0: tensor<4xui4>) -> tensor<4xui4> {
// CHECK-NEXT:    %c = stablehlo.constant dense<3> : tensor<4xui4>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<5> : tensor<4xui4>
// CHECK-NEXT:    %0 = stablehlo.multiply %c, %c_0 : tensor<4xui4>
// CHECK-NEXT:    %1 = stablehlo.divide %arg0, %0 : tensor<4xui4>
// CHECK-NEXT:    return %1 : tensor<4xui4>
// CHECK-NEXT:  }

// DivMulConst must not reassociate (x * c1) / c2 when x * c1 can wrap.
func.func @divmul_i8_wrap(%x: tensor<4xi8>) -> tensor<4xi8> {
  %c4 = stablehlo.constant dense<4> : tensor<4xi8>
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  %0 = stablehlo.multiply %x, %c4 : tensor<4xi8>
  %1 = stablehlo.divide %0, %c2 : tensor<4xi8>
  return %1 : tensor<4xi8>
}

// CHECK-LABEL: func.func @divmul_i8_wrap(%arg0: tensor<4xi8>) -> tensor<4xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<4> : tensor<4xi8>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<2> : tensor<4xi8>
// CHECK-NEXT:    %0 = stablehlo.multiply %arg0, %c : tensor<4xi8>
// CHECK-NEXT:    %1 = stablehlo.divide %0, %c_0 : tensor<4xi8>
// CHECK-NEXT:    return %1 : tensor<4xi8>
// CHECK-NEXT:  }

// Unsigned divisibility must use urem (130 % 126 == 4 != 0 in ui8, even though
// signed -126 % 126 == 0).
func.func @divmul_ui8_urem() -> tensor<2xui8> {
  %x = stablehlo.iota dim = 0 : tensor<2xui8>
  %c130 = stablehlo.constant dense<130> : tensor<2xui8>
  %c126 = stablehlo.constant dense<126> : tensor<2xui8>
  %0 = stablehlo.multiply %x, %c130 : tensor<2xui8>
  %1 = stablehlo.divide %0, %c126 : tensor<2xui8>
  return %1 : tensor<2xui8>
}

// CHECK-LABEL: func.func @divmul_ui8_urem() -> tensor<2xui8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<126> : tensor<2xui8>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<130> : tensor<2xui8>
// CHECK-NEXT:    %0 = stablehlo.iota dim = 0 : tensor<2xui8>
// CHECK-NEXT:    %1 = stablehlo.multiply %0, %c_0 : tensor<2xui8>
// CHECK-NEXT:    %2 = stablehlo.divide %1, %c : tensor<2xui8>
// CHECK-NEXT:    return %2 : tensor<2xui8>
// CHECK-NEXT:  }

// Signed INT_MIN / -1 overflows c1 / c2 and must not be reassociated.
func.func @divmul_i8_min_div_neg1() -> tensor<2xi8> {
  %x = stablehlo.iota dim = 0 : tensor<2xi8>
  %cmin = stablehlo.constant dense<-128> : tensor<2xi8>
  %cn1 = stablehlo.constant dense<-1> : tensor<2xi8>
  %0 = stablehlo.multiply %x, %cmin : tensor<2xi8>
  %1 = stablehlo.divide %0, %cn1 : tensor<2xi8>
  return %1 : tensor<2xi8>
}

// CHECK-LABEL: func.func @divmul_i8_min_div_neg1() -> tensor<2xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<-1> : tensor<2xi8>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<-128> : tensor<2xi8>
// CHECK-NEXT:    %0 = stablehlo.iota dim = 0 : tensor<2xi8>
// CHECK-NEXT:    %1 = stablehlo.multiply %0, %c_0 : tensor<2xi8>
// CHECK-NEXT:    %2 = stablehlo.divide %1, %c : tensor<2xi8>
// CHECK-NEXT:    return %2 : tensor<2xi8>
// CHECK-NEXT:  }

// When x's provable range guarantees x * c1 cannot overflow and c2 divides c1,
// DivMulConst still reassociates for both signed and unsigned integers.
func.func @divmul_i8_bounded_safe() -> tensor<4xi8> {
  %x = stablehlo.iota dim = 0 : tensor<4xi8>
  %c6 = stablehlo.constant dense<6> : tensor<4xi8>
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  %0 = stablehlo.multiply %x, %c6 : tensor<4xi8>
  %1 = stablehlo.divide %0, %c2 : tensor<4xi8>
  return %1 : tensor<4xi8>
}

// CHECK-LABEL: func.func @divmul_i8_bounded_safe() -> tensor<4xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<2> : tensor<4xi8>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<6> : tensor<4xi8>
// CHECK-NEXT:    %0 = stablehlo.iota dim = 0 : tensor<4xi8>
// CHECK-NEXT:    %1 = stablehlo.divide %c_0, %c : tensor<4xi8>
// CHECK-NEXT:    %2 = stablehlo.multiply %0, %1 : tensor<4xi8>
// CHECK-NEXT:    return %2 : tensor<4xi8>
// CHECK-NEXT:  }

func.func @divmul_ui8_bounded_safe() -> tensor<4xui8> {
  %x = stablehlo.iota dim = 0 : tensor<4xui8>
  %c6 = stablehlo.constant dense<6> : tensor<4xui8>
  %c2 = stablehlo.constant dense<2> : tensor<4xui8>
  %0 = stablehlo.multiply %x, %c6 : tensor<4xui8>
  %1 = stablehlo.divide %0, %c2 : tensor<4xui8>
  return %1 : tensor<4xui8>
}

// CHECK-LABEL: func.func @divmul_ui8_bounded_safe() -> tensor<4xui8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<2> : tensor<4xui8>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<6> : tensor<4xui8>
// CHECK-NEXT:    %0 = stablehlo.iota dim = 0 : tensor<4xui8>
// CHECK-NEXT:    %1 = stablehlo.divide %c_0, %c : tensor<4xui8>
// CHECK-NEXT:    %2 = stablehlo.multiply %0, %1 : tensor<4xui8>
// CHECK-NEXT:    return %2 : tensor<4xui8>
// CHECK-NEXT:  }

// DivideDivideSimplify must not rewrite integer divisions.
func.func @divide_divide_int_case1(%a: tensor<4xi32>, %b: tensor<4xi32>, %c: tensor<4xi32>) -> tensor<4xi32> {
  %0 = stablehlo.divide %b, %c : tensor<4xi32>
  %1 = stablehlo.divide %a, %0 : tensor<4xi32>
  return %1 : tensor<4xi32>
}

// CHECK-LABEL: func.func @divide_divide_int_case1(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>, %arg2: tensor<4xi32>) -> tensor<4xi32> {
// CHECK-NEXT:    %0 = stablehlo.divide %arg1, %arg2 : tensor<4xi32>
// CHECK-NEXT:    %1 = stablehlo.divide %arg0, %0 : tensor<4xi32>
// CHECK-NEXT:    return %1 : tensor<4xi32>
// CHECK-NEXT:  }

func.func @divide_divide_int_case2(%a: tensor<4xi32>, %b: tensor<4xi32>, %c: tensor<4xi32>) -> tensor<4xi32> {
  %0 = stablehlo.divide %a, %b : tensor<4xi32>
  %1 = stablehlo.divide %0, %c : tensor<4xi32>
  return %1 : tensor<4xi32>
}

// CHECK-LABEL: func.func @divide_divide_int_case2(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>, %arg2: tensor<4xi32>) -> tensor<4xi32> {
// CHECK-NEXT:    %0 = stablehlo.divide %arg0, %arg1 : tensor<4xi32>
// CHECK-NEXT:    %1 = stablehlo.divide %0, %arg2 : tensor<4xi32>
// CHECK-NEXT:    return %1 : tensor<4xi32>
// CHECK-NEXT:  }

func.func @divide_divide_int_case3(%a: tensor<4xi32>, %b: tensor<4xi32>, %c: tensor<4xi32>, %d: tensor<4xi32>) -> tensor<4xi32> {
  %0 = stablehlo.divide %a, %b : tensor<4xi32>
  %1 = stablehlo.divide %c, %d : tensor<4xi32>
  %2 = stablehlo.divide %0, %1 : tensor<4xi32>
  return %2 : tensor<4xi32>
}

// CHECK-LABEL: func.func @divide_divide_int_case3(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>, %arg2: tensor<4xi32>, %arg3: tensor<4xi32>) -> tensor<4xi32> {
// CHECK-NEXT:    %0 = stablehlo.divide %arg0, %arg1 : tensor<4xi32>
// CHECK-NEXT:    %1 = stablehlo.divide %arg2, %arg3 : tensor<4xi32>
// CHECK-NEXT:    %2 = stablehlo.divide %0, %1 : tensor<4xi32>
// CHECK-NEXT:    return %2 : tensor<4xi32>
// CHECK-NEXT:  }

// Float DivideDivideSimplify still fires.
func.func @divide_divide_float(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>) -> tensor<4xf32> {
  %0 = stablehlo.divide %b, %c : tensor<4xf32>
  %1 = stablehlo.divide %a, %0 : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// CHECK-LABEL: func.func @divide_divide_float(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xf32>) -> tensor<4xf32> {
// CHECK-NEXT:    %0 = stablehlo.multiply %arg0, %arg2 : tensor<4xf32>
// CHECK-NEXT:    %1 = stablehlo.divide %0, %arg1 : tensor<4xf32>
// CHECK-NEXT:    return %1 : tensor<4xf32>
// CHECK-NEXT:  }
