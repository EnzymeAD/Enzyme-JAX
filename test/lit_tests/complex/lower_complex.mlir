// RUN: enzymexlamlir-opt --lower-complex-operations="concat-dimension=first" %s | FileCheck %s --check-prefixes=CHECK,FIRST --implicit-check-not=unrealized_conversion_cast
// RUN: enzymexlamlir-opt --lower-complex-operations="concat-dimension=last" %s | FileCheck %s --check-prefix=LAST --implicit-check-not=unrealized_conversion_cast

// CHECK-LABEL: @add_complex
func.func @add_complex(%arg0: tensor<complex<f32>>, %arg1: tensor<complex<f32>>) -> tensor<complex<f32>> {
  // CHECK: %[[REAL0:.*]] = stablehlo.real %arg0
  // CHECK: %[[IMAG0:.*]] = stablehlo.imag %arg0
  // CHECK: %[[REAL1:.*]] = stablehlo.real %arg1
  // CHECK: %[[IMAG1:.*]] = stablehlo.imag %arg1
  // CHECK: %[[ADD:.*]] = stablehlo.add
  // CHECK: %[[RES:.*]] = stablehlo.complex
  // CHECK: return %[[RES]]
  %0 = stablehlo.add %arg0, %arg1 : tensor<complex<f32>>
  return %0 : tensor<complex<f32>>
}

// CHECK-LABEL: @mul_complex
func.func @mul_complex(%arg0: tensor<complex<f32>>, %arg1: tensor<complex<f32>>) -> tensor<complex<f32>> {
  // CHECK: stablehlo.subtract
  // CHECK: stablehlo.add
  // CHECK: stablehlo.complex
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<complex<f32>>
  return %0 : tensor<complex<f32>>
}

// A quotient uses Smith's algorithm: the smaller part of the divisor over the
// larger, chosen per element, and the dividend's parts swapped and the
// imaginary part negated where the imaginary part of the divisor is larger.
// CHECK-LABEL: func.func @div_complex(
// CHECK-SAME: %[[ARE:[^:]*]]: tensor<4xf32>, %[[AIM:[^:]*]]: tensor<4xf32>, %[[BRE:[^:]*]]: tensor<4xf32>, %[[BIM:[^:]*]]: tensor<4xf32>
// CHECK-DAG: %[[A:.*]] = stablehlo.reshape %[[ARE]] : (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK-DAG: %[[B:.*]] = stablehlo.reshape %[[AIM]] : (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK-DAG: %[[C:.*]] = stablehlo.reshape %[[BRE]] : (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK-DAG: %[[D:.*]] = stablehlo.reshape %[[BIM]] : (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK: %[[ABS_C:.*]] = stablehlo.abs %[[C]]
// CHECK: %[[ABS_D:.*]] = stablehlo.abs %[[D]]
// CHECK: %[[REAL_LARGER:.*]] = stablehlo.compare GE, %[[ABS_C]], %[[ABS_D]]
// CHECK: %[[LARGER:.*]] = stablehlo.select %[[REAL_LARGER]], %[[C]], %[[D]]
// CHECK: %[[SMALLER:.*]] = stablehlo.select %[[REAL_LARGER]], %[[D]], %[[C]]
// CHECK: %[[RATIO:.*]] = stablehlo.divide %[[SMALLER]], %[[LARGER]]
// CHECK: %[[SMALLER_RATIO:.*]] = stablehlo.multiply %[[SMALLER]], %[[RATIO]]
// CHECK: %[[DENOMINATOR:.*]] = stablehlo.add %[[LARGER]], %[[SMALLER_RATIO]]
// CHECK: %[[X:.*]] = stablehlo.select %[[REAL_LARGER]], %[[A]], %[[B]]
// CHECK: %[[Y:.*]] = stablehlo.select %[[REAL_LARGER]], %[[B]], %[[A]]
// CHECK: %[[Y_RATIO:.*]] = stablehlo.multiply %[[Y]], %[[RATIO]]
// CHECK: %[[X_RATIO:.*]] = stablehlo.multiply %[[X]], %[[RATIO]]
// CHECK: %[[REAL_NUMERATOR:.*]] = stablehlo.add %[[X]], %[[Y_RATIO]]
// CHECK: %[[IMAG_NUMERATOR:.*]] = stablehlo.subtract %[[Y]], %[[X_RATIO]]
// CHECK: %[[REAL:.*]] = stablehlo.divide %[[REAL_NUMERATOR]], %[[DENOMINATOR]]
// CHECK: %[[IMAG_OR_NEGATED:.*]] = stablehlo.divide %[[IMAG_NUMERATOR]], %[[DENOMINATOR]]
// CHECK: %[[NEGATED:.*]] = stablehlo.negate %[[IMAG_OR_NEGATED]]
// CHECK: %[[IMAG:.*]] = stablehlo.select %[[REAL_LARGER]], %[[IMAG_OR_NEGATED]], %[[NEGATED]]
// CHECK: stablehlo.reshape %[[REAL]]
// CHECK: stablehlo.reshape %[[IMAG]]
// LAST-LABEL: func.func @div_complex(
// LAST: stablehlo.compare GE, %{{.*}}, %{{.*}} : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x1xi1>
// LAST: stablehlo.negate %{{.*}} : tensor<4x1xf32>
func.func @div_complex(%are: tensor<4xf32>, %aim: tensor<4xf32>, %bre: tensor<4xf32>, %bim: tensor<4xf32>) -> tensor<4xcomplex<f32>> {
  %a = stablehlo.complex %are, %aim : tensor<4xcomplex<f32>>
  %b = stablehlo.complex %bre, %bim : tensor<4xcomplex<f32>>
  %0 = stablehlo.divide %a, %b : tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// CHECK-LABEL: @real_imag
func.func @real_imag(%arg0: tensor<complex<f32>>) -> (tensor<f32>, tensor<f32>) {
  // CHECK: stablehlo.real %arg0
  // CHECK: stablehlo.imag %arg0
  %0 = stablehlo.real %arg0 : (tensor<complex<f32>>) -> tensor<f32>
  %1 = stablehlo.imag %arg0 : (tensor<complex<f32>>) -> tensor<f32>
  return %0, %1 : tensor<f32>, tensor<f32>
}

// CHECK-LABEL: @create_complex
func.func @create_complex(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<complex<f32>> {
  // CHECK: stablehlo.complex %arg0, %arg1
  %0 = stablehlo.complex %arg0, %arg1 : (tensor<f32>, tensor<f32>) -> tensor<complex<f32>>
  return %0 : tensor<complex<f32>>
}

// A complex argument feeding a converted op is packed with its unit pair
// dimension added before the concatenate.
// FIRST-LABEL: func.func @complex_argument_feeds_converted_op(
// FIRST-SAME: %[[A:[^:]*]]: tensor<4x3xcomplex<f32>>
// FIRST: %[[RE:.*]] = stablehlo.real %[[A]]
// FIRST: %[[IM:.*]] = stablehlo.imag %[[A]]
// FIRST: %[[RE1:.*]] = stablehlo.reshape %[[RE]] : (tensor<4x3xf32>) -> tensor<1x4x3xf32>
// FIRST: %[[IM1:.*]] = stablehlo.reshape %[[IM]] : (tensor<4x3xf32>) -> tensor<1x4x3xf32>
// FIRST: %[[P:.*]] = stablehlo.concatenate %[[RE1]], %[[IM1]], dim = 0 : {{.*}} -> tensor<2x4x3xf32>
// FIRST: stablehlo.transpose %[[P]], dims = [0, 2, 1] : (tensor<2x4x3xf32>) -> tensor<2x3x4xf32>
// LAST-LABEL: func.func @complex_argument_feeds_converted_op(
// LAST-SAME: %[[A:[^:]*]]: tensor<4x3xcomplex<f32>>
// LAST: %[[RE:.*]] = stablehlo.real %[[A]]
// LAST: %[[IM:.*]] = stablehlo.imag %[[A]]
// LAST: %[[RE1:.*]] = stablehlo.reshape %[[RE]] : (tensor<4x3xf32>) -> tensor<4x3x1xf32>
// LAST: %[[IM1:.*]] = stablehlo.reshape %[[IM]] : (tensor<4x3xf32>) -> tensor<4x3x1xf32>
// LAST: %[[P:.*]] = stablehlo.concatenate %[[RE1]], %[[IM1]], dim = 2 : {{.*}} -> tensor<4x3x2xf32>
// LAST: stablehlo.transpose %[[P]], dims = [1, 0, 2] : (tensor<4x3x2xf32>) -> tensor<3x4x2xf32>
func.func @complex_argument_feeds_converted_op(%a: tensor<4x3xcomplex<f32>>) -> tensor<3x4xf32> {
  %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<4x3xcomplex<f32>>) -> tensor<3x4xcomplex<f32>>
  %r = stablehlo.real %t : (tensor<3x4xcomplex<f32>>) -> tensor<3x4xf32>
  return %r : tensor<3x4xf32>
}

// The operand's pair dimension maps to the result's.
// FIRST-LABEL: func.func @broadcast_in_dim(
// FIRST: stablehlo.broadcast_in_dim %{{.*}}, dims = [0, 3, 2] : (tensor<2x4x3xf32>) -> tensor<2x2x3x4xf32>
// LAST-LABEL: func.func @broadcast_in_dim(
// LAST: stablehlo.broadcast_in_dim %{{.*}}, dims = [2, 1, 3] : (tensor<4x3x2xf32>) -> tensor<2x3x4x2xf32>
func.func @broadcast_in_dim(%re: tensor<4x3xf32>, %im: tensor<4x3xf32>) -> tensor<2x3x4xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4x3xcomplex<f32>>
  %0 = stablehlo.broadcast_in_dim %c, dims = [2, 1] : (tensor<4x3xcomplex<f32>>) -> tensor<2x3x4xcomplex<f32>>
  return %0 : tensor<2x3x4xcomplex<f32>>
}

// Padding by a complex zero is one pad of the packed tensor by a real zero,
// taken from the converted padding constant.
// FIRST-LABEL: func.func @pad_zero(
// FIRST: %[[PV:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// FIRST: %[[PART:.*]] = stablehlo.slice %[[PV]] [0:1]
// FIRST: %[[ZERO:.*]] = stablehlo.reshape %[[PART]] : (tensor<1xf32>) -> tensor<f32>
// FIRST: stablehlo.pad %{{.*}}, %[[ZERO]], low = [0, 1, 0], high = [0, 0, 2], interior = [0, 0, 0] : (tensor<2x2x3xf32>, tensor<f32>) -> tensor<2x3x5xf32>
// LAST-LABEL: func.func @pad_zero(
// LAST: %[[PV:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// LAST: %[[PART:.*]] = stablehlo.slice %[[PV]] [0:1]
// LAST: %[[ZERO:.*]] = stablehlo.reshape %[[PART]] : (tensor<1xf32>) -> tensor<f32>
// LAST: stablehlo.pad %{{.*}}, %[[ZERO]], low = [1, 0, 0], high = [0, 2, 0], interior = [0, 0, 0] : (tensor<2x3x2xf32>, tensor<f32>) -> tensor<3x5x2xf32>
func.func @pad_zero(%re: tensor<2x3xf32>, %im: tensor<2x3xf32>) -> tensor<3x5xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
  %zero = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  %0 = stablehlo.pad %c, %zero, low = [1, 0], high = [0, 2], interior = [0, 0] : (tensor<2x3xcomplex<f32>>, tensor<complex<f32>>) -> tensor<3x5xcomplex<f32>>
  return %0 : tensor<3x5xcomplex<f32>>
}

// A padding value with different parts pads each part by its own scalar.
// FIRST-LABEL: func.func @pad_unequal_parts(
// FIRST-SAME: %[[RE:[^:]*]]: tensor<2x3xf32>, %[[IM:[^:]*]]: tensor<2x3xf32>
// FIRST: %[[RE1:.*]] = stablehlo.reshape %[[RE]]
// FIRST: %[[IM1:.*]] = stablehlo.reshape %[[IM]]
// FIRST: %[[PV:.*]] = stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// FIRST: %[[PVRE:.*]] = stablehlo.slice %[[PV]] [0:1]
// FIRST: %[[SRE:.*]] = stablehlo.reshape %[[PVRE]] : (tensor<1xf32>) -> tensor<f32>
// FIRST: %[[PADRE:.*]] = stablehlo.pad %[[RE1]], %[[SRE]], low = [0, 1, 0], high = [0, 0, 2], interior = [0, 0, 0]
// FIRST: %[[PVIM:.*]] = stablehlo.slice %[[PV]] [1:2]
// FIRST: %[[SIM:.*]] = stablehlo.reshape %[[PVIM]] : (tensor<1xf32>) -> tensor<f32>
// FIRST: %[[PADIM:.*]] = stablehlo.pad %[[IM1]], %[[SIM]], low = [0, 1, 0], high = [0, 0, 2], interior = [0, 0, 0]
// FIRST: stablehlo.concatenate %[[PADRE]], %[[PADIM]], dim = 0 : {{.*}} -> tensor<2x3x5xf32>
// LAST-LABEL: func.func @pad_unequal_parts(
// LAST-SAME: %[[RE:[^:]*]]: tensor<2x3xf32>, %[[IM:[^:]*]]: tensor<2x3xf32>
// LAST: %[[RE1:.*]] = stablehlo.reshape %[[RE]]
// LAST: %[[IM1:.*]] = stablehlo.reshape %[[IM]]
// LAST: %[[PV:.*]] = stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// LAST: %[[PVRE:.*]] = stablehlo.slice %[[PV]] [0:1]
// LAST: %[[SRE:.*]] = stablehlo.reshape %[[PVRE]] : (tensor<1xf32>) -> tensor<f32>
// LAST: %[[PADRE:.*]] = stablehlo.pad %[[RE1]], %[[SRE]], low = [1, 0, 0], high = [0, 2, 0], interior = [0, 0, 0]
// LAST: %[[PVIM:.*]] = stablehlo.slice %[[PV]] [1:2]
// LAST: %[[SIM:.*]] = stablehlo.reshape %[[PVIM]] : (tensor<1xf32>) -> tensor<f32>
// LAST: %[[PADIM:.*]] = stablehlo.pad %[[IM1]], %[[SIM]], low = [1, 0, 0], high = [0, 2, 0], interior = [0, 0, 0]
// LAST: stablehlo.concatenate %[[PADRE]], %[[PADIM]], dim = 2 : {{.*}} -> tensor<3x5x2xf32>
func.func @pad_unequal_parts(%re: tensor<2x3xf32>, %im: tensor<2x3xf32>) -> tensor<3x5xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
  %value = stablehlo.constant dense<(1.000000e+00,2.000000e+00)> : tensor<complex<f32>>
  %0 = stablehlo.pad %c, %value, low = [1, 0], high = [0, 2], interior = [0, 0] : (tensor<2x3xcomplex<f32>>, tensor<complex<f32>>) -> tensor<3x5xcomplex<f32>>
  return %0 : tensor<3x5xcomplex<f32>>
}

// A reshape keeps the pair dimension where it is.
// FIRST-LABEL: func.func @reshape(
// FIRST: stablehlo.reshape %{{.*}} : (tensor<2x2x3xf32>) -> tensor<2x6xf32>
// LAST-LABEL: func.func @reshape(
// LAST: stablehlo.reshape %{{.*}} : (tensor<2x3x2xf32>) -> tensor<6x2xf32>
func.func @reshape(%re: tensor<2x3xf32>, %im: tensor<2x3xf32>) -> tensor<6xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
  %0 = stablehlo.reshape %c : (tensor<2x3xcomplex<f32>>) -> tensor<6xcomplex<f32>>
  return %0 : tensor<6xcomplex<f32>>
}

// A splat whose parts are equal stays a splat.
// FIRST-LABEL: func.func @constant_splat_equal_parts(
// FIRST: stablehlo.constant dense<0.000000e+00> : tensor<2x2x3xf32>
// LAST-LABEL: func.func @constant_splat_equal_parts(
// LAST: stablehlo.constant dense<0.000000e+00> : tensor<2x3x2xf32>
func.func @constant_splat_equal_parts() -> tensor<2x3xf32> {
  %0 = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2x3xcomplex<f32>>
  %1 = stablehlo.real %0 : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}

// A splat whose parts differ is a broadcast of the pair along the pair
// dimension.
// FIRST-LABEL: func.func @constant_splat_unequal_parts(
// FIRST: %[[PAIR:.*]] = stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// FIRST: stablehlo.broadcast_in_dim %[[PAIR]], dims = [0] : (tensor<2xf32>) -> tensor<2x2x3xf32>
// LAST-LABEL: func.func @constant_splat_unequal_parts(
// LAST: %[[PAIR:.*]] = stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// LAST: stablehlo.broadcast_in_dim %[[PAIR]], dims = [2] : (tensor<2xf32>) -> tensor<2x3x2xf32>
func.func @constant_splat_unequal_parts() -> tensor<2x3xf32> {
  %0 = stablehlo.constant dense<(1.000000e+00,2.000000e+00)> : tensor<2x3xcomplex<f32>>
  %1 = stablehlo.imag %0 : (tensor<2x3xcomplex<f32>>) -> tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}

// A dense constant's parts are laid out in the packed shape's row-major order.
// FIRST-LABEL: func.func @constant_dense(
// FIRST: stablehlo.constant dense<{{\[}}[1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>
// LAST-LABEL: func.func @constant_dense(
// LAST: stablehlo.constant dense<{{\[}}[1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>
func.func @constant_dense() -> tensor<2xf32> {
  %0 = stablehlo.constant dense<[(1.000000e+00,2.000000e+00), (3.000000e+00,4.000000e+00)]> : tensor<2xcomplex<f32>>
  %1 = stablehlo.imag %0 : (tensor<2xcomplex<f32>>) -> tensor<2xf32>
  return %1 : tensor<2xf32>
}

// A dynamic slice takes both parts: index 0 and size 2 on the pair dimension.
// FIRST-LABEL: func.func @dynamic_slice(
// FIRST-SAME: %[[I:[^:]*]]: tensor<i32>, %[[J:[^:]*]]: tensor<i32>
// FIRST: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// FIRST: stablehlo.dynamic_slice %{{.*}}, %[[ZERO]], %[[I]], %[[J]], sizes = [2, 2, 3] : {{.*}} -> tensor<2x2x3xf32>
// LAST-LABEL: func.func @dynamic_slice(
// LAST-SAME: %[[I:[^:]*]]: tensor<i32>, %[[J:[^:]*]]: tensor<i32>
// LAST: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// LAST: stablehlo.dynamic_slice %{{.*}}, %[[I]], %[[J]], %[[ZERO]], sizes = [2, 3, 2] : {{.*}} -> tensor<2x3x2xf32>
func.func @dynamic_slice(%re: tensor<4x6xf32>, %im: tensor<4x6xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<2x3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4x6xcomplex<f32>>
  %0 = stablehlo.dynamic_slice %c, %i, %j, sizes = [2, 3] : (tensor<4x6xcomplex<f32>>, tensor<i32>, tensor<i32>) -> tensor<2x3xcomplex<f32>>
  return %0 : tensor<2x3xcomplex<f32>>
}

// The split and concat dimensions move past a leading pair dimension.
// FIRST-LABEL: func.func @all_to_all(
// FIRST: "stablehlo.all_to_all"(%{{.*}}) <{concat_dimension = 2 : i64, {{.*}}split_dimension = 1 : i64}> : (tensor<2x4x2xf32>) -> tensor<2x2x4xf32>
// LAST-LABEL: func.func @all_to_all(
// LAST: "stablehlo.all_to_all"(%{{.*}}) <{concat_dimension = 1 : i64, {{.*}}split_dimension = 0 : i64}> : (tensor<4x2x2xf32>) -> tensor<2x4x2xf32>
func.func @all_to_all(%re: tensor<4x2xf32>, %im: tensor<4x2xf32>) -> tensor<2x4xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4x2xcomplex<f32>>
  %0 = "stablehlo.all_to_all"(%c) {split_dimension = 0 : i64, concat_dimension = 1 : i64, split_count = 2 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<4x2xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
  return %0 : tensor<2x4xcomplex<f32>>
}

// The gather dimension moves past a leading pair dimension.
// FIRST-LABEL: func.func @all_gather(
// FIRST: "stablehlo.all_gather"(%{{.*}}) <{all_gather_dim = 2 : i64, {{.*}}}> : (tensor<2x2x3xf32>) -> tensor<2x2x6xf32>
// LAST-LABEL: func.func @all_gather(
// LAST: "stablehlo.all_gather"(%{{.*}}) <{all_gather_dim = 1 : i64, {{.*}}}> : (tensor<2x3x2xf32>) -> tensor<2x6x2xf32>
func.func @all_gather(%re: tensor<2x3xf32>, %im: tensor<2x3xf32>) -> tensor<2x6xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
  %0 = "stablehlo.all_gather"(%c) {all_gather_dim = 1 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xcomplex<f32>>) -> tensor<2x6xcomplex<f32>>
  return %0 : tensor<2x6xcomplex<f32>>
}

// The concatenate dimension moves past a leading pair dimension.
// FIRST-LABEL: func.func @concatenate(
// FIRST: %[[X:.*]] = stablehlo.concatenate {{.*}} -> tensor<2x2x3xf32>
// FIRST: stablehlo.concatenate %[[X]], %[[X]], dim = 1 : {{.*}} -> tensor<2x4x3xf32>
// LAST-LABEL: func.func @concatenate(
// LAST: %[[X:.*]] = stablehlo.concatenate {{.*}} -> tensor<2x3x2xf32>
// LAST: stablehlo.concatenate %[[X]], %[[X]], dim = 0 : {{.*}} -> tensor<4x3x2xf32>
func.func @concatenate(%re: tensor<2x3xf32>, %im: tensor<2x3xf32>) -> tensor<4x3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
  %0 = stablehlo.concatenate %c, %c, dim = 0 : (tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<4x3xcomplex<f32>>
  return %0 : tensor<4x3xcomplex<f32>>
}

// The conjugate negates the imaginary part.
// FIRST-LABEL: func.func @conj(
// FIRST-SAME: %[[RE:[^:]*]]: tensor<3xf32>, %[[IM:[^:]*]]: tensor<3xf32>
// FIRST: %[[RE1:.*]] = stablehlo.reshape %[[RE]]
// FIRST: %[[IM1:.*]] = stablehlo.reshape %[[IM]]
// FIRST: %[[NEG:.*]] = stablehlo.negate %[[IM1]] : tensor<1x3xf32>
// FIRST: stablehlo.concatenate %[[RE1]], %[[NEG]], dim = 0
// LAST-LABEL: func.func @conj(
// LAST-SAME: %[[RE:[^:]*]]: tensor<3xf32>, %[[IM:[^:]*]]: tensor<3xf32>
// LAST: %[[RE1:.*]] = stablehlo.reshape %[[RE]]
// LAST: %[[IM1:.*]] = stablehlo.reshape %[[IM]]
// LAST: %[[NEG:.*]] = stablehlo.negate %[[IM1]] : tensor<3x1xf32>
// LAST: stablehlo.concatenate %[[RE1]], %[[NEG]], dim = 1
func.func @conj(%re: tensor<3xf32>, %im: tensor<3xf32>) -> tensor<3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<3xcomplex<f32>>
  %0 = chlo.conj %c : tensor<3xcomplex<f32>> -> tensor<3xcomplex<f32>>
  return %0 : tensor<3xcomplex<f32>>
}

// A padding value that is an argument pads each part by its own scalar.
// FIRST-LABEL: func.func @pad_argument_value(
// FIRST: %[[PV:.*]] = stablehlo.concatenate {{.*}} -> tensor<2xf32>
// FIRST: %[[PVRE:.*]] = stablehlo.slice %[[PV]] [0:1]
// FIRST: %[[SRE:.*]] = stablehlo.reshape %[[PVRE]] : (tensor<1xf32>) -> tensor<f32>
// FIRST: stablehlo.pad %{{.*}}, %[[SRE]], low = [0, 1], high = [0, 0], interior = [0, 1]
// FIRST: %[[PVIM:.*]] = stablehlo.slice %[[PV]] [1:2]
// FIRST: %[[SIM:.*]] = stablehlo.reshape %[[PVIM]] : (tensor<1xf32>) -> tensor<f32>
// FIRST: stablehlo.pad %{{.*}}, %[[SIM]], low = [0, 1], high = [0, 0], interior = [0, 1]
// LAST-LABEL: func.func @pad_argument_value(
// LAST: %[[PV:.*]] = stablehlo.concatenate {{.*}} -> tensor<2xf32>
// LAST: %[[PVRE:.*]] = stablehlo.slice %[[PV]] [0:1]
// LAST: %[[SRE:.*]] = stablehlo.reshape %[[PVRE]] : (tensor<1xf32>) -> tensor<f32>
// LAST: stablehlo.pad %{{.*}}, %[[SRE]], low = [1, 0], high = [0, 0], interior = [1, 0]
// LAST: %[[PVIM:.*]] = stablehlo.slice %[[PV]] [1:2]
// LAST: %[[SIM:.*]] = stablehlo.reshape %[[PVIM]] : (tensor<1xf32>) -> tensor<f32>
// LAST: stablehlo.pad %{{.*}}, %[[SIM]], low = [1, 0], high = [0, 0], interior = [1, 0]
func.func @pad_argument_value(%re: tensor<2xf32>, %im: tensor<2xf32>, %value: tensor<complex<f32>>) -> tensor<4xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2xcomplex<f32>>
  %0 = stablehlo.pad %c, %value, low = [1], high = [0], interior = [1] : (tensor<2xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// A rank-0 constant with different parts is the pair itself.
// FIRST-LABEL: func.func @constant_scalar_unequal_parts(
// FIRST: stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// LAST-LABEL: func.func @constant_scalar_unequal_parts(
// LAST: stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
func.func @constant_scalar_unequal_parts() -> tensor<f32> {
  %0 = stablehlo.constant dense<(1.000000e+00,2.000000e+00)> : tensor<complex<f32>>
  %1 = stablehlo.imag %0 : (tensor<complex<f32>>) -> tensor<f32>
  return %1 : tensor<f32>
}

// A collective with several complex operands converts every result.
// FIRST-LABEL: func.func @all_to_all_multiple_results(
// FIRST: %[[R:.*]]:2 = "stablehlo.all_to_all"(%{{.*}}, %{{.*}}) <{concat_dimension = 2 : i64, {{.*}}split_dimension = 1 : i64}> : (tensor<2x4x2xf32>, tensor<2x4x2xf32>) -> (tensor<2x2x4xf32>, tensor<2x2x4xf32>)
// FIRST-DAG: stablehlo.slice %[[R]]#0
// FIRST-DAG: stablehlo.slice %[[R]]#1
// LAST-LABEL: func.func @all_to_all_multiple_results(
// LAST: %[[R:.*]]:2 = "stablehlo.all_to_all"(%{{.*}}, %{{.*}}) <{concat_dimension = 1 : i64, {{.*}}split_dimension = 0 : i64}> : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> (tensor<2x4x2xf32>, tensor<2x4x2xf32>)
// LAST-DAG: stablehlo.slice %[[R]]#0
// LAST-DAG: stablehlo.slice %[[R]]#1
func.func @all_to_all_multiple_results(%re: tensor<4x2xf32>, %im: tensor<4x2xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %c = stablehlo.complex %re, %im : tensor<4x2xcomplex<f32>>
  %d = stablehlo.complex %im, %re : tensor<4x2xcomplex<f32>>
  %0:2 = "stablehlo.all_to_all"(%c, %d) {split_dimension = 0 : i64, concat_dimension = 1 : i64, split_count = 2 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<4x2xcomplex<f32>>, tensor<4x2xcomplex<f32>>) -> (tensor<2x4xcomplex<f32>>, tensor<2x4xcomplex<f32>>)
  %1 = stablehlo.real %0#0 : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xf32>
  %2 = stablehlo.imag %0#1 : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xf32>
  return %1, %2 : tensor<2x4xf32>, tensor<2x4xf32>
}

// With the pair dimension first, a collective mixing complex and real operands
// stays complex: its one gather dimension cannot fit both. With the pair
// dimension last it converts.
// FIRST-LABEL: func.func @all_gather_mixed_operands(
// FIRST: "stablehlo.all_gather"(%{{.*}}, %{{.*}}) <{all_gather_dim = 1 : i64, {{.*}}}> : (tensor<2x3xcomplex<f32>>, tensor<2x3xf32>) -> (tensor<2x6xcomplex<f32>>, tensor<2x6xf32>)
// LAST-LABEL: func.func @all_gather_mixed_operands(
// LAST: "stablehlo.all_gather"(%{{.*}}, %{{.*}}) <{all_gather_dim = 1 : i64, {{.*}}}> : (tensor<2x3x2xf32>, tensor<2x3xf32>) -> (tensor<2x6x2xf32>, tensor<2x6xf32>)
func.func @all_gather_mixed_operands(%a: tensor<2x3xcomplex<f32>>, %b: tensor<2x3xf32>) -> (tensor<2x6xcomplex<f32>>, tensor<2x6xf32>) {
  %0:2 = "stablehlo.all_gather"(%a, %b) {all_gather_dim = 1 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x3xcomplex<f32>>, tensor<2x3xf32>) -> (tensor<2x6xcomplex<f32>>, tensor<2x6xf32>)
  return %0#0, %0#1 : tensor<2x6xcomplex<f32>>, tensor<2x6xf32>
}

// A `complex` both returned and used by a converted op converts, and the
// return rebuilds both complex values from their parts.
// FIRST-LABEL: func.func @complex_returned_and_used(
// FIRST: stablehlo.add {{.*}} : tensor<1x4xf32>
// FIRST: %[[C:.*]] = stablehlo.complex
// FIRST: %[[S:.*]] = stablehlo.complex
// FIRST: return %[[C]], %[[S]]
// LAST-LABEL: func.func @complex_returned_and_used(
// LAST: stablehlo.add {{.*}} : tensor<4x1xf32>
// LAST: %[[C:.*]] = stablehlo.complex
// LAST: %[[S:.*]] = stablehlo.complex
// LAST: return %[[C]], %[[S]]
func.func @complex_returned_and_used(%re: tensor<4xf32>, %im: tensor<4xf32>) -> (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) {
  %c = stablehlo.complex %re, %im : tensor<4xcomplex<f32>>
  %s = stablehlo.add %c, %c : tensor<4xcomplex<f32>>
  return %c, %s : tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>
}

// A predicate per element is broadcast along the pair dimension.
// FIRST-LABEL: func.func @select_per_element(
// FIRST-SAME: %[[P:[^:]*]]: tensor<2x3xi1>
// FIRST: %[[PP:.*]] = stablehlo.broadcast_in_dim %[[P]], dims = [1, 2] : (tensor<2x3xi1>) -> tensor<2x2x3xi1>
// FIRST: stablehlo.select %[[PP]], %{{.*}}, %{{.*}} : tensor<2x2x3xi1>, tensor<2x2x3xf32>
// LAST-LABEL: func.func @select_per_element(
// LAST-SAME: %[[P:[^:]*]]: tensor<2x3xi1>
// LAST: %[[PP:.*]] = stablehlo.broadcast_in_dim %[[P]], dims = [0, 1] : (tensor<2x3xi1>) -> tensor<2x3x2xi1>
// LAST: stablehlo.select %[[PP]], %{{.*}}, %{{.*}} : tensor<2x3x2xi1>, tensor<2x3x2xf32>
func.func @select_per_element(%p: tensor<2x3xi1>, %re: tensor<2x3xf32>, %im: tensor<2x3xf32>) -> tensor<2x3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
  %d = stablehlo.complex %im, %re : tensor<2x3xcomplex<f32>>
  %0 = stablehlo.select %p, %c, %d : (tensor<2x3xi1>, tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x3xcomplex<f32>>
  return %0 : tensor<2x3xcomplex<f32>>
}

// A scalar predicate selects both parts at once.
// FIRST-LABEL: func.func @select_scalar_predicate(
// FIRST-SAME: %[[P:[^:]*]]: tensor<i1>
// FIRST: stablehlo.select %[[P]], %{{.*}}, %{{.*}} : tensor<i1>, tensor<2x2x3xf32>
// LAST-LABEL: func.func @select_scalar_predicate(
// LAST-SAME: %[[P:[^:]*]]: tensor<i1>
// LAST: stablehlo.select %[[P]], %{{.*}}, %{{.*}} : tensor<i1>, tensor<2x3x2xf32>
func.func @select_scalar_predicate(%p: tensor<i1>, %re: tensor<2x3xf32>, %im: tensor<2x3xf32>) -> tensor<2x3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<2x3xcomplex<f32>>
  %d = stablehlo.complex %im, %re : tensor<2x3xcomplex<f32>>
  %0 = stablehlo.select %p, %c, %d : (tensor<i1>, tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x3xcomplex<f32>>
  return %0 : tensor<2x3xcomplex<f32>>
}

// A dynamic update writes both parts: index 0 on the pair dimension.
// FIRST-LABEL: func.func @dynamic_update_slice(
// FIRST-SAME: %[[I:[^:]*]]: tensor<i32>, %[[J:[^:]*]]: tensor<i32>
// FIRST: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// FIRST: stablehlo.dynamic_update_slice %{{.*}}, %{{.*}}, %[[ZERO]], %[[I]], %[[J]] : (tensor<2x4x6xf32>, tensor<2x2x3xf32>, {{.*}}) -> tensor<2x4x6xf32>
// LAST-LABEL: func.func @dynamic_update_slice(
// LAST-SAME: %[[I:[^:]*]]: tensor<i32>, %[[J:[^:]*]]: tensor<i32>
// LAST: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
// LAST: stablehlo.dynamic_update_slice %{{.*}}, %{{.*}}, %[[I]], %[[J]], %[[ZERO]] : (tensor<4x6x2xf32>, tensor<2x3x2xf32>, {{.*}}) -> tensor<4x6x2xf32>
func.func @dynamic_update_slice(%re: tensor<4x6xf32>, %im: tensor<4x6xf32>, %ure: tensor<2x3xf32>, %uim: tensor<2x3xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<4x6xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4x6xcomplex<f32>>
  %u = stablehlo.complex %ure, %uim : tensor<2x3xcomplex<f32>>
  %0 = stablehlo.dynamic_update_slice %c, %u, %i, %j : (tensor<4x6xcomplex<f32>>, tensor<2x3xcomplex<f32>>, tensor<i32>, tensor<i32>) -> tensor<4x6xcomplex<f32>>
  return %0 : tensor<4x6xcomplex<f32>>
}

// A gather takes the pair dimension whole, as the offset dimension at the
// result's pair dimension; the operand's dimensions move past a leading one.
// FIRST-LABEL: func.func @gather(
// FIRST: "stablehlo.gather"(%{{.*}}, %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 2, 4, 5, 1>}> : (tensor<2x4x5x6xf32>, tensor<1xi64>) -> tensor<2x4x5x1xf32>
// LAST-LABEL: func.func @gather(
// LAST: "stablehlo.gather"(%{{.*}}, %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 3], collapsed_slice_dims = [2], start_index_map = [2], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 4, 5, 1, 2>}> : (tensor<4x5x6x2xf32>, tensor<1xi64>) -> tensor<4x5x1x2xf32>
func.func @gather(%re: tensor<4x5x6xf32>, %im: tensor<4x5x6xf32>, %index: tensor<1xi64>) -> tensor<4x5x1xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4x5x6xcomplex<f32>>
  %0 = "stablehlo.gather"(%c, %index) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1], collapsed_slice_dims = [2], start_index_map = [2], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 4, 5, 1>}> : (tensor<4x5x6xcomplex<f32>>, tensor<1xi64>) -> tensor<4x5x1xcomplex<f32>>
  return %0 : tensor<4x5x1xcomplex<f32>>
}

// A sum from a complex zero is one real sum of the packed tensor that keeps
// the pair dimension.
// FIRST-LABEL: func.func @reduce_sum_zero_start(
// FIRST: %[[START:.*]] = stablehlo.reshape %{{.*}} : (tensor<1xf32>) -> tensor<f32>
// FIRST: stablehlo.reduce(%{{.*}} init: %[[START]]) applies stablehlo.add across dimensions = [1] : (tensor<2x4x3xf32>, tensor<f32>) -> tensor<2x3xf32>
// LAST-LABEL: func.func @reduce_sum_zero_start(
// LAST: %[[START:.*]] = stablehlo.reshape %{{.*}} : (tensor<1xf32>) -> tensor<f32>
// LAST: stablehlo.reduce(%{{.*}} init: %[[START]]) applies stablehlo.add across dimensions = [0] : (tensor<4x3x2xf32>, tensor<f32>) -> tensor<3x2xf32>
func.func @reduce_sum_zero_start(%re: tensor<4x3xf32>, %im: tensor<4x3xf32>) -> tensor<3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4x3xcomplex<f32>>
  %zero = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  %0 = stablehlo.reduce(%c init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4x3xcomplex<f32>>, tensor<complex<f32>>) -> tensor<3xcomplex<f32>>
  return %0 : tensor<3xcomplex<f32>>
}

// A start with different parts sums each part from its own start.
// CHECK-LABEL: func.func @reduce_sum_unequal_start(
// CHECK: %[[START:.*]] = stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// CHECK: %[[REAL_START_SLICE:.*]] = stablehlo.slice %[[START]] [0:1]
// CHECK: %[[REAL_START:.*]] = stablehlo.reshape %[[REAL_START_SLICE]] : (tensor<1xf32>) -> tensor<f32>
// CHECK: %[[REAL:.*]] = stablehlo.reduce(%{{.*}} init: %[[REAL_START]]) applies stablehlo.add across dimensions = [0] : (tensor<4x3xf32>, tensor<f32>) -> tensor<3xf32>
// CHECK: %[[IMAG_START_SLICE:.*]] = stablehlo.slice %[[START]] [1:2]
// CHECK: %[[IMAG_START:.*]] = stablehlo.reshape %[[IMAG_START_SLICE]] : (tensor<1xf32>) -> tensor<f32>
// CHECK: %[[IMAG:.*]] = stablehlo.reduce(%{{.*}} init: %[[IMAG_START]]) applies stablehlo.add across dimensions = [0] : (tensor<4x3xf32>, tensor<f32>) -> tensor<3xf32>
// CHECK: stablehlo.reshape %[[REAL]]
// CHECK: stablehlo.reshape %[[IMAG]]
// LAST-LABEL: func.func @reduce_sum_unequal_start(
// LAST: %[[START:.*]] = stablehlo.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// LAST: %[[REAL_START_SLICE:.*]] = stablehlo.slice %[[START]] [0:1]
// LAST: %[[REAL_START:.*]] = stablehlo.reshape %[[REAL_START_SLICE]] : (tensor<1xf32>) -> tensor<f32>
// LAST: %[[REAL:.*]] = stablehlo.reduce(%{{.*}} init: %[[REAL_START]]) applies stablehlo.add across dimensions = [0] : (tensor<4x3xf32>, tensor<f32>) -> tensor<3xf32>
// LAST: %[[IMAG_START_SLICE:.*]] = stablehlo.slice %[[START]] [1:2]
// LAST: %[[IMAG_START:.*]] = stablehlo.reshape %[[IMAG_START_SLICE]] : (tensor<1xf32>) -> tensor<f32>
// LAST: %[[IMAG:.*]] = stablehlo.reduce(%{{.*}} init: %[[IMAG_START]]) applies stablehlo.add across dimensions = [0] : (tensor<4x3xf32>, tensor<f32>) -> tensor<3xf32>
// LAST: stablehlo.reshape %[[REAL]]
// LAST: stablehlo.reshape %[[IMAG]]
func.func @reduce_sum_unequal_start(%re: tensor<4x3xf32>, %im: tensor<4x3xf32>) -> tensor<3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4x3xcomplex<f32>>
  %start = stablehlo.constant dense<(1.000000e+00,2.000000e+00)> : tensor<complex<f32>>
  %0 = stablehlo.reduce(%c init: %start) applies stablehlo.add across dimensions = [0] : (tensor<4x3xcomplex<f32>>, tensor<complex<f32>>) -> tensor<3xcomplex<f32>>
  return %0 : tensor<3xcomplex<f32>>
}

// A reduction other than a sum stays complex, body included.
// CHECK-LABEL: func.func @reduce_product_alone(
// CHECK: stablehlo.reduce(%{{.*}} init: %{{.*}}) applies stablehlo.multiply across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
// LAST-LABEL: func.func @reduce_product_alone(
// LAST: stablehlo.reduce(%{{.*}} init: %{{.*}}) applies stablehlo.multiply across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
func.func @reduce_product_alone(%arg0: tensor<4xcomplex<f32>>, %one: tensor<complex<f32>>) -> tensor<complex<f32>> {
  %0 = stablehlo.reduce(%arg0 init: %one) applies stablehlo.multiply across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
  return %0 : tensor<complex<f32>>
}

// A summing all-reduce sums the packed values with a real body.
// FIRST-LABEL: func.func @all_reduce_sum(
// FIRST: "stablehlo.all_reduce"(%{{.*}})
// FIRST-NEXT: ^bb0(%[[X:.*]]: tensor<f32>, %[[Y:.*]]: tensor<f32>):
// FIRST-NEXT: %[[SUM:.*]] = stablehlo.add %[[X]], %[[Y]] : tensor<f32>
// FIRST-NEXT: stablehlo.return %[[SUM]] : tensor<f32>
// FIRST-NEXT: }) : (tensor<2x3xf32>) -> tensor<2x3xf32>
// LAST-LABEL: func.func @all_reduce_sum(
// LAST: "stablehlo.all_reduce"(%{{.*}})
// LAST-NEXT: ^bb0(%[[X:.*]]: tensor<f32>, %[[Y:.*]]: tensor<f32>):
// LAST-NEXT: %[[SUM:.*]] = stablehlo.add %[[X]], %[[Y]] : tensor<f32>
// LAST-NEXT: stablehlo.return %[[SUM]] : tensor<f32>
// LAST-NEXT: }) : (tensor<3x2xf32>) -> tensor<3x2xf32>
func.func @all_reduce_sum(%re: tensor<3xf32>, %im: tensor<3xf32>) -> tensor<3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<3xcomplex<f32>>
  %0 = "stablehlo.all_reduce"(%c) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
  ^bb0(%x: tensor<complex<f32>>, %y: tensor<complex<f32>>):
    %sum = stablehlo.add %x, %y : tensor<complex<f32>>
    stablehlo.return %sum : tensor<complex<f32>>
  }) : (tensor<3xcomplex<f32>>) -> tensor<3xcomplex<f32>>
  return %0 : tensor<3xcomplex<f32>>
}

// A collective permute moves the packed value.
// FIRST-LABEL: func.func @collective_permute(
// FIRST: "stablehlo.collective_permute"(%{{.*}}) {{.*}} : (tensor<2x3xf32>) -> tensor<2x3xf32>
// LAST-LABEL: func.func @collective_permute(
// LAST: "stablehlo.collective_permute"(%{{.*}}) {{.*}} : (tensor<3x2xf32>) -> tensor<3x2xf32>
func.func @collective_permute(%re: tensor<3xf32>, %im: tensor<3xf32>) -> tensor<3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<3xcomplex<f32>>
  %0 = "stablehlo.collective_permute"(%c) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>}> : (tensor<3xcomplex<f32>>) -> tensor<3xcomplex<f32>>
  return %0 : tensor<3xcomplex<f32>>
}

// An optimization barrier carries the packed values.
// FIRST-LABEL: func.func @optimization_barrier_complex(
// FIRST: %[[B:.*]]:2 = stablehlo.optimization_barrier %{{.*}}, %{{.*}} : tensor<2x3xf32>, tensor<2x3xf32>
// FIRST-DAG: stablehlo.slice %[[B]]#0 [0:1, 0:3]
// FIRST-DAG: stablehlo.slice %[[B]]#1 [0:1, 0:3]
// LAST-LABEL: func.func @optimization_barrier_complex(
// LAST: %[[B:.*]]:2 = stablehlo.optimization_barrier %{{.*}}, %{{.*}} : tensor<3x2xf32>, tensor<3x2xf32>
// LAST-DAG: stablehlo.slice %[[B]]#0 [0:3, 0:1]
// LAST-DAG: stablehlo.slice %[[B]]#1 [0:3, 0:1]
func.func @optimization_barrier_complex(%re: tensor<3xf32>, %im: tensor<3xf32>) -> tensor<3xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<3xcomplex<f32>>
  %d = stablehlo.add %c, %c : tensor<3xcomplex<f32>>
  %0:2 = stablehlo.optimization_barrier %c, %d : tensor<3xcomplex<f32>>, tensor<3xcomplex<f32>>
  %1 = stablehlo.add %0#0, %0#1 : tensor<3xcomplex<f32>>
  return %1 : tensor<3xcomplex<f32>>
}

// An optimization barrier over complex and real values packs only the
// complex ones.
// FIRST-LABEL: func.func @optimization_barrier_mixed(
// FIRST-SAME: %[[R:[^:]*]]: tensor<4xf32>
// FIRST: %[[B:.*]]:2 = stablehlo.optimization_barrier %[[R]], %{{.*}} : tensor<4xf32>, tensor<2x3xf32>
// FIRST: return %{{.*}}, %[[B]]#0 : tensor<3xcomplex<f32>>, tensor<4xf32>
// LAST-LABEL: func.func @optimization_barrier_mixed(
// LAST-SAME: %[[R:[^:]*]]: tensor<4xf32>
// LAST: %[[B:.*]]:2 = stablehlo.optimization_barrier %[[R]], %{{.*}} : tensor<4xf32>, tensor<3x2xf32>
// LAST: return %{{.*}}, %[[B]]#0 : tensor<3xcomplex<f32>>, tensor<4xf32>
func.func @optimization_barrier_mixed(%re: tensor<3xf32>, %im: tensor<3xf32>, %r: tensor<4xf32>) -> (tensor<3xcomplex<f32>>, tensor<4xf32>) {
  %c = stablehlo.complex %re, %im : tensor<3xcomplex<f32>>
  %0:2 = stablehlo.optimization_barrier %r, %c : tensor<4xf32>, tensor<3xcomplex<f32>>
  return %0#1, %0#0 : tensor<3xcomplex<f32>>, tensor<4xf32>
}

// A complex product is four real products of the parts:
// (a + ib)(c + id) = (ac - bd) + i(ad + bc).
// FIRST-LABEL: func.func @dot_general(
// FIRST-SAME: %[[ARE:[^:]*]]: tensor<2x4xf32>, %[[AIM:[^:]*]]: tensor<2x4xf32>, %[[BRE:[^:]*]]: tensor<4x3xf32>, %[[BIM:[^:]*]]: tensor<4x3xf32>
// FIRST-DAG: %[[PACKED_ARE:.*]] = stablehlo.reshape %[[ARE]] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
// FIRST-DAG: %[[PACKED_AIM:.*]] = stablehlo.reshape %[[AIM]] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
// FIRST-DAG: %[[PACKED_BRE:.*]] = stablehlo.reshape %[[BRE]] : (tensor<4x3xf32>) -> tensor<1x4x3xf32>
// FIRST-DAG: %[[PACKED_BIM:.*]] = stablehlo.reshape %[[BIM]] : (tensor<4x3xf32>) -> tensor<1x4x3xf32>
// FIRST-DAG: %[[A:.*]] = stablehlo.reshape %[[PACKED_ARE]] : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
// FIRST-DAG: %[[B:.*]] = stablehlo.reshape %[[PACKED_AIM]] : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
// FIRST-DAG: %[[C:.*]] = stablehlo.reshape %[[PACKED_BRE]] : (tensor<1x4x3xf32>) -> tensor<4x3xf32>
// FIRST-DAG: %[[D:.*]] = stablehlo.reshape %[[PACKED_BIM]] : (tensor<1x4x3xf32>) -> tensor<4x3xf32>
// FIRST-DAG: %[[AC:.*]] = stablehlo.dot_general %[[A]], %[[C]], contracting_dims = [1] x [0]
// FIRST-DAG: %[[BD:.*]] = stablehlo.dot_general %[[B]], %[[D]], contracting_dims = [1] x [0]
// FIRST-DAG: %[[AD:.*]] = stablehlo.dot_general %[[A]], %[[D]], contracting_dims = [1] x [0]
// FIRST-DAG: %[[BC:.*]] = stablehlo.dot_general %[[B]], %[[C]], contracting_dims = [1] x [0]
// FIRST-DAG: %[[REAL:.*]] = stablehlo.subtract %[[AC]], %[[BD]] : tensor<2x3xf32>
// FIRST-DAG: %[[IMAG:.*]] = stablehlo.add %[[AD]], %[[BC]] : tensor<2x3xf32>
// LAST-LABEL: func.func @dot_general(
// LAST-SAME: %[[ARE:[^:]*]]: tensor<2x4xf32>, %[[AIM:[^:]*]]: tensor<2x4xf32>, %[[BRE:[^:]*]]: tensor<4x3xf32>, %[[BIM:[^:]*]]: tensor<4x3xf32>
// LAST-DAG: %[[PACKED_ARE:.*]] = stablehlo.reshape %[[ARE]] : (tensor<2x4xf32>) -> tensor<2x4x1xf32>
// LAST-DAG: %[[PACKED_AIM:.*]] = stablehlo.reshape %[[AIM]] : (tensor<2x4xf32>) -> tensor<2x4x1xf32>
// LAST-DAG: %[[PACKED_BRE:.*]] = stablehlo.reshape %[[BRE]] : (tensor<4x3xf32>) -> tensor<4x3x1xf32>
// LAST-DAG: %[[PACKED_BIM:.*]] = stablehlo.reshape %[[BIM]] : (tensor<4x3xf32>) -> tensor<4x3x1xf32>
// LAST-DAG: %[[A:.*]] = stablehlo.reshape %[[PACKED_ARE]] : (tensor<2x4x1xf32>) -> tensor<2x4xf32>
// LAST-DAG: %[[B:.*]] = stablehlo.reshape %[[PACKED_AIM]] : (tensor<2x4x1xf32>) -> tensor<2x4xf32>
// LAST-DAG: %[[C:.*]] = stablehlo.reshape %[[PACKED_BRE]] : (tensor<4x3x1xf32>) -> tensor<4x3xf32>
// LAST-DAG: %[[D:.*]] = stablehlo.reshape %[[PACKED_BIM]] : (tensor<4x3x1xf32>) -> tensor<4x3xf32>
// LAST-DAG: %[[AC:.*]] = stablehlo.dot_general %[[A]], %[[C]], contracting_dims = [1] x [0]
// LAST-DAG: %[[BD:.*]] = stablehlo.dot_general %[[B]], %[[D]], contracting_dims = [1] x [0]
// LAST-DAG: %[[AD:.*]] = stablehlo.dot_general %[[A]], %[[D]], contracting_dims = [1] x [0]
// LAST-DAG: %[[BC:.*]] = stablehlo.dot_general %[[B]], %[[C]], contracting_dims = [1] x [0]
// LAST-DAG: %[[REAL:.*]] = stablehlo.subtract %[[AC]], %[[BD]] : tensor<2x3xf32>
// LAST-DAG: %[[IMAG:.*]] = stablehlo.add %[[AD]], %[[BC]] : tensor<2x3xf32>
func.func @dot_general(%are: tensor<2x4xf32>, %aim: tensor<2x4xf32>, %bre: tensor<4x3xf32>, %bim: tensor<4x3xf32>) -> tensor<2x3xcomplex<f32>> {
  %a = stablehlo.complex %are, %aim : tensor<2x4xcomplex<f32>>
  %b = stablehlo.complex %bre, %bim : tensor<4x3xcomplex<f32>>
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x4xcomplex<f32>>, tensor<4x3xcomplex<f32>>) -> tensor<2x3xcomplex<f32>>
  return %0 : tensor<2x3xcomplex<f32>>
}

// A loop carries the packed value, and its body computes on it.
// FIRST-LABEL: func.func @while_carries_complex(
// FIRST: stablehlo.while(%[[I:.*]] = %{{.*}}, %[[V:.*]] = %{{.*}}) : tensor<i32>, tensor<2x4xf32>
// FIRST: stablehlo.slice %[[V]] [0:1, 0:4]
// FIRST: %[[W:.*]] = stablehlo.concatenate {{.*}} -> tensor<2x4xf32>
// FIRST: stablehlo.return %{{.*}}, %[[W]] : tensor<i32>, tensor<2x4xf32>
// LAST-LABEL: func.func @while_carries_complex(
// LAST: stablehlo.while(%[[I:.*]] = %{{.*}}, %[[V:.*]] = %{{.*}}) : tensor<i32>, tensor<4x2xf32>
// LAST: stablehlo.slice %[[V]] [0:4, 0:1]
// LAST: %[[W:.*]] = stablehlo.concatenate {{.*}} -> tensor<4x2xf32>
// LAST: stablehlo.return %{{.*}}, %[[W]] : tensor<i32>, tensor<4x2xf32>
func.func @while_carries_complex(%re: tensor<4xf32>, %im: tensor<4xf32>) -> tensor<4xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4xcomplex<f32>>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %0:2 = stablehlo.while(%i = %zero, %v = %c) : tensor<i32>, tensor<4xcomplex<f32>>
   cond {
    %three = stablehlo.constant dense<3> : tensor<i32>
    %p = stablehlo.compare LT, %i, %three : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %one = stablehlo.constant dense<1> : tensor<i32>
    %next = stablehlo.add %i, %one : tensor<i32>
    %w = stablehlo.add %v, %v : tensor<4xcomplex<f32>>
    stablehlo.return %next, %w : tensor<i32>, tensor<4xcomplex<f32>>
  }
  return %0#1 : tensor<4xcomplex<f32>>
}

// Each branch of a case returns the packed value.
// FIRST-LABEL: func.func @case_returns_complex(
// FIRST: "stablehlo.case"
// FIRST: stablehlo.return %{{.*}} : tensor<2x4xf32>
// FIRST: stablehlo.return %{{.*}} : tensor<2x4xf32>
// FIRST: }) : (tensor<i32>) -> tensor<2x4xf32>
// LAST-LABEL: func.func @case_returns_complex(
// LAST: "stablehlo.case"
// LAST: stablehlo.return %{{.*}} : tensor<4x2xf32>
// LAST: stablehlo.return %{{.*}} : tensor<4x2xf32>
// LAST: }) : (tensor<i32>) -> tensor<4x2xf32>
func.func @case_returns_complex(%k: tensor<i32>, %re: tensor<4xf32>, %im: tensor<4xf32>) -> tensor<4xcomplex<f32>> {
  %c = stablehlo.complex %re, %im : tensor<4xcomplex<f32>>
  %0 = "stablehlo.case"(%k) ({
    %s = stablehlo.add %c, %c : tensor<4xcomplex<f32>>
    stablehlo.return %s : tensor<4xcomplex<f32>>
  }, {
    stablehlo.return %c : tensor<4xcomplex<f32>>
  }) : (tensor<i32>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// An op with no conversion and no converted neighbour stays complex.
// FIRST-LABEL: func.func @unconverted_op_alone(
// FIRST: stablehlo.reverse %{{.*}}, dims = [0] : tensor<2xcomplex<f32>>
// LAST-LABEL: func.func @unconverted_op_alone(
// LAST: stablehlo.reverse %{{.*}}, dims = [0] : tensor<2xcomplex<f32>>
func.func @unconverted_op_alone(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>> {
  %0 = stablehlo.reverse %arg0, dims = [0] : tensor<2xcomplex<f32>>
  return %0 : tensor<2xcomplex<f32>>
}

// An op with no conversion keeps its region whole: the scatter's summing
// combiner stays complex, terminator included.
// FIRST-LABEL: func.func @scatter_add_alone(
// FIRST: %[[SUM:.*]] = stablehlo.add %{{.*}}, %{{.*}} : tensor<complex<f32>>
// FIRST-NEXT: stablehlo.return %[[SUM]] : tensor<complex<f32>>
// LAST-LABEL: func.func @scatter_add_alone(
// LAST: %[[SUM:.*]] = stablehlo.add %{{.*}}, %{{.*}} : tensor<complex<f32>>
// LAST-NEXT: stablehlo.return %[[SUM]] : tensor<complex<f32>>
func.func @scatter_add_alone(%a: tensor<4xcomplex<f32>>, %i: tensor<1x1xi64>, %u: tensor<1xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %0 = "stablehlo.scatter"(%a, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%x: tensor<complex<f32>>, %y: tensor<complex<f32>>):
    %sum = stablehlo.add %x, %y : tensor<complex<f32>>
    stablehlo.return %sum : tensor<complex<f32>>
  }) : (tensor<4xcomplex<f32>>, tensor<1x1xi64>, tensor<1xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// A constant held as a resource has no conversion and stays complex.
// FIRST-LABEL: func.func @constant_resource(
// FIRST: stablehlo.constant dense_resource<complex_pairs> : tensor<2xcomplex<f32>>
// LAST-LABEL: func.func @constant_resource(
// LAST: stablehlo.constant dense_resource<complex_pairs> : tensor<2xcomplex<f32>>
func.func @constant_resource() -> tensor<2xcomplex<f32>> {
  %0 = stablehlo.constant dense_resource<complex_pairs> : tensor<2xcomplex<f32>>
  return %0 : tensor<2xcomplex<f32>>
}

{-#
  dialect_resources: {
    builtin: {
      complex_pairs: "0x040000000000803F000000400000404000008040"
    }
  }
#-}
