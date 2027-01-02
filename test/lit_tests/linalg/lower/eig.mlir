// RUN: enzymexlamlir-opt --lower-enzymexla-linalg %s | FileCheck %s

func.func @real(%arg0: tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>) {
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>
}

// CHECK-LABEL: func.func @real(
// CHECK: %[[EIG:[^ :]+]]:4 = enzymexla.lapack.geev %arg0 : (tensor<8x8xf32>) -> (tensor<8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
// CHECK: return %[[EIG]]#0, %[[EIG]]#1, %[[EIG]]#2, %[[EIG]]#3 :

func.func @complex_batched(%arg0: tensor<4x3x8x8xcomplex<f32>>) -> (tensor<4x3x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>) {
  %0:4 = enzymexla.linalg.eig %arg0 : (tensor<4x3x8x8xcomplex<f32>>) -> (tensor<4x3x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x3x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>
}

// CHECK-LABEL: func.func @complex_batched(
// CHECK: %[[EIG:[^ :]+]]:4 = enzymexla.lapack.geev %arg0 : (tensor<4x3x8x8xcomplex<f32>>) -> (tensor<4x3x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3x8x8xcomplex<f32>>, tensor<4x3xi32>)
// CHECK: return %[[EIG]]#0, %[[EIG]]#1, %[[EIG]]#2, %[[EIG]]#3 :

func.func @hermitian_real(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>) {
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>
}

// the left and right eigenvectors are the same
// CHECK-LABEL: func.func @hermitian_real(
// CHECK: %[[EIG:[^ :]+]]:3 = enzymexla.lapack.syevd %arg0 <uplo = F> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
// CHECK: return %[[EIG]]#0, %[[EIG]]#1, %[[EIG]]#1, %[[EIG]]#2 :

func.func @hermitian_complex_batched(%arg0: tensor<4x8x8xcomplex<f32>>) -> (tensor<4x8xf32>, tensor<4x8x8xcomplex<f32>>, tensor<4x8x8xcomplex<f32>>, tensor<4xi32>) {
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian}> : (tensor<4x8x8xcomplex<f32>>) -> (tensor<4x8xf32>, tensor<4x8x8xcomplex<f32>>, tensor<4x8x8xcomplex<f32>>, tensor<4xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x8xf32>, tensor<4x8x8xcomplex<f32>>, tensor<4x8x8xcomplex<f32>>, tensor<4xi32>
}

// CHECK-LABEL: func.func @hermitian_complex_batched(
// CHECK: %[[EIG:[^ :]+]]:3 = enzymexla.lapack.heevd %arg0 <uplo = F> : (tensor<4x8x8xcomplex<f32>>) -> (tensor<4x8xf32>, tensor<4x8x8xcomplex<f32>>, tensor<4xi32>)
// CHECK: return %[[EIG]]#0, %[[EIG]]#1, %[[EIG]]#1, %[[EIG]]#2 :

func.func @uplo_real(%arg0: tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>) {
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian, uplo = #enzymexla.uplo<U>}> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @uplo_real(
// CHECK: %[[EIG:[^ :]+]]:3 = enzymexla.lapack.syevd %arg0 <uplo = U> : (tensor<8x8xf32>) -> (tensor<8xf32>, tensor<8x8xf32>, tensor<i32>)
// CHECK: return %[[EIG]]#0, %[[EIG]]#1, %[[EIG]]#1, %[[EIG]]#2 :

func.func @uplo_complex(%arg0: tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>) {
  %0:4 = enzymexla.linalg.eig %arg0 <{hermitian, uplo = #enzymexla.uplo<L>}> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>, tensor<i32>
}

// CHECK-LABEL: func.func @uplo_complex(
// CHECK: %[[EIG:[^ :]+]]:3 = enzymexla.lapack.heevd %arg0 <uplo = L> : (tensor<8x8xcomplex<f32>>) -> (tensor<8xf32>, tensor<8x8xcomplex<f32>>, tensor<i32>)
// CHECK: return %[[EIG]]#0, %[[EIG]]#1, %[[EIG]]#1, %[[EIG]]#2 :
