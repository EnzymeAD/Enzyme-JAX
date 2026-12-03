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

// An op with no conversion and no converted neighbour stays complex.
// FIRST-LABEL: func.func @unconverted_op_alone(
// FIRST: stablehlo.reverse %{{.*}}, dims = [0] : tensor<2xcomplex<f32>>
// LAST-LABEL: func.func @unconverted_op_alone(
// LAST: stablehlo.reverse %{{.*}}, dims = [0] : tensor<2xcomplex<f32>>
func.func @unconverted_op_alone(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xcomplex<f32>> {
  %0 = stablehlo.reverse %arg0, dims = [0] : tensor<2xcomplex<f32>>
  return %0 : tensor<2xcomplex<f32>>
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
