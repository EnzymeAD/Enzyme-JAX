// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=nextfloat outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --arith-raise --canonicalize --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=nextfloat outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=REVERSE
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=scale_exponent outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=SCALE
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=flip_sign outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=FLIP

// nextfloat(x) * x, with nextfloat as raised from a Julia kernel.
func.func @nextfloat(%x: tensor<2xf32>) -> tensor<2xf32> {
  %zero = stablehlo.constant dense<0> : tensor<2xi32>
  %one = stablehlo.constant dense<1> : tensor<i32>
  %ones = stablehlo.broadcast_in_dim %one, dims = [] : (tensor<i32>) -> tensor<2xi32>
  %minus_one = stablehlo.constant dense<-1> : tensor<2xi32>
  %inf = stablehlo.constant dense<2139095040> : tensor<2xi32>
  %sign = stablehlo.constant dense<-2147483648> : tensor<2xi32>
  %ordered = stablehlo.compare EQ, %x, %x : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
  %bits = stablehlo.bitcast_convert %x : (tensor<2xf32>) -> tensor<2xi32>
  %abs = stablehlo.abs %x : tensor<2xf32>
  %mag = stablehlo.bitcast_convert %abs : (tensor<2xf32>) -> tensor<2xi32>
  %positive = stablehlo.compare GT, %bits, %minus_one, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
  %nonzero = stablehlo.compare NE, %mag, %zero, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
  %dec = stablehlo.add %mag, %minus_one : tensor<2xi32>
  %neg_mag = stablehlo.select %nonzero, %dec, %ones : tensor<2xi1>, tensor<2xi32>
  %is_inf = stablehlo.compare EQ, %mag, %inf, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
  %inc = stablehlo.add %mag, %ones : tensor<2xi32>
  %pos_mag = stablehlo.select %is_inf, %inf, %inc : tensor<2xi1>, tensor<2xi32>
  %new_mag = stablehlo.select %positive, %pos_mag, %neg_mag : tensor<2xi1>, tensor<2xi32>
  %not_positive = stablehlo.not %positive : tensor<2xi1>
  %negative = stablehlo.and %not_positive, %nonzero : tensor<2xi1>
  %signed = stablehlo.or %new_mag, %sign : tensor<2xi32>
  %new_bits = stablehlo.select %negative, %signed, %new_mag : tensor<2xi1>, tensor<2xi32>
  %next = stablehlo.bitcast_convert %new_bits : (tensor<2xi32>) -> tensor<2xf32>
  %res = stablehlo.select %ordered, %next, %x : tensor<2xi1>, tensor<2xf32>
  %r = stablehlo.multiply %res, %x : tensor<2xf32>
  return %r : tensor<2xf32>
}

// The tangent of nextfloat(x) is zero, except for a NaN x, which is returned as is.
// FORWARD-LABEL:  func.func @nextfloat(
// FORWARD-SAME:     %[[X:.+]]: tensor<2xf32>, %[[DX:.+]]: tensor<2xf32>)
// FORWARD-DAG:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// FORWARD-DAG:    %[[ORD:.+]] = stablehlo.compare EQ, %[[X]], %[[X]]
// FORWARD-DAG:    %[[NEXT:.+]] = stablehlo.bitcast_convert %{{.+}} : (tensor<2xi32>) -> tensor<2xf32>
// FORWARD-DAG:    %[[DRES:.+]] = stablehlo.select %[[ORD]], %[[ZERO]], %[[DX]]
// FORWARD-DAG:    %[[RES:.+]] = stablehlo.select %[[ORD]], %[[NEXT]], %[[X]]
// FORWARD-NOT:    stablehlo.bitcast_convert
// FORWARD:        return

// REVERSE-LABEL:  func.func @nextfloat(
// REVERSE-SAME:     %[[X:.+]]: tensor<2xf32>, %[[DR:.+]]: tensor<2xf32>)
// REVERSE-DAG:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// REVERSE-DAG:    %[[ORD:.+]] = stablehlo.compare EQ, %[[X]], %[[X]]
// REVERSE-DAG:    %[[NEXT:.+]] = stablehlo.bitcast_convert %{{.+}} : (tensor<2xi32>) -> tensor<2xf32>
// REVERSE-DAG:    %[[RES:.+]] = stablehlo.select %[[ORD]], %[[NEXT]], %[[X]]
// REVERSE-DAG:    %[[D0:.+]] = stablehlo.multiply %[[DR]], %[[X]]
// REVERSE-DAG:    %[[D1:.+]] = stablehlo.multiply %[[DR]], %[[RES]]
// REVERSE-DAG:    %[[D2:.+]] = stablehlo.select %[[ORD]], %[[ZERO]], %[[D0]]
// REVERSE:        %[[DX:.+]] = stablehlo.add %[[D1]], %[[D2]]
// REVERSE-NEXT:   return %[[DX]]

// Adding to the exponent doubles x, so the bitcasts must not be inactive.
func.func @scale_exponent(%x: tensor<2xf32>) -> tensor<2xf32> {
  %c = stablehlo.constant dense<8388608> : tensor<2xi32>
  %bits = stablehlo.bitcast_convert %x : (tensor<2xf32>) -> tensor<2xi32>
  %scaled = stablehlo.add %bits, %c : tensor<2xi32>
  %r = stablehlo.bitcast_convert %scaled : (tensor<2xi32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// SCALE: could not compute the adjoint for this operation {{.*}}stablehlo.bitcast_convert

// Flipping the sign bit negates x.
func.func @flip_sign(%x: tensor<2xf32>) -> tensor<2xf32> {
  %c = stablehlo.constant dense<-2147483648> : tensor<2xi32>
  %bits = stablehlo.bitcast_convert %x : (tensor<2xf32>) -> tensor<2xi32>
  %flipped = stablehlo.xor %bits, %c : tensor<2xi32>
  %r = stablehlo.bitcast_convert %flipped : (tensor<2xi32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// FLIP: could not compute the adjoint for this operation {{.*}}stablehlo.bitcast_convert
