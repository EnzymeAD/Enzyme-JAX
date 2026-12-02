// RUN: enzymexlamlir-opt --split-input-file --distributed-lower-fft-to-dot=block-size=2 %s | FileCheck %s

// 4 = 2 * 2 at block size 2: the forward twiddles are
// w_4^(k1 n2) = [[1, 1], [1, -i]]. Signed zeros are incidental.
// CHECK-LABEL: func.func @fft_twiddles
// CHECK-DAG: %[[COS:.*]] = stablehlo.constant dense<{{\[}}[1.000000e+00, 1.000000e+00], [1.000000e+00, {{-?}}0.000000e+00]]> : tensor<2x2xf32>
// CHECK-DAG: %[[SIN:.*]] = stablehlo.constant dense<{{\[}}[{{-?}}0.000000e+00, {{-?}}0.000000e+00], [{{-?}}0.000000e+00, -1.000000e+00]]> : tensor<2x2xf32>
// CHECK-DAG: stablehlo.broadcast_in_dim %[[COS]], dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2xf32>
// CHECK-DAG: stablehlo.broadcast_in_dim %[[SIN]], dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2xf32>
func.func @fft_twiddles(%x: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [4] : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// -----

// The inverse twiddles are conjugated, [[1, 1], [1, i]], and 1/N = 1/4 is
// folded into the last stage's matrices only: the first stage's are unscaled.
// CHECK-LABEL: func.func @ifft_twiddles
// CHECK: stablehlo.constant dense<{{\[}}[1.000000e+00, 1.000000e+00], [1.000000e+00, -1.000000e+00]]> : tensor<2x2xf32>
// CHECK-DAG: %[[SIN:.*]] = stablehlo.constant dense<{{\[}}[{{-?}}0.000000e+00, {{-?}}0.000000e+00], [{{-?}}0.000000e+00, 1.000000e+00]]> : tensor<2x2xf32>
// CHECK-DAG: stablehlo.broadcast_in_dim %[[SIN]], dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2xf32>
// CHECK: stablehlo.constant dense<{{\[}}[2.500000e-01, 2.500000e-01], [2.500000e-01, -2.500000e-01]]> : tensor<2x2xf32>
func.func @ifft_twiddles(%x: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = IFFT, length = [4] : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// -----

// 8 = 2 * (2 * 2) at block size 2 takes three levels; 1/N = 1/8 is folded
// into the last level's matrices only.
// CHECK-LABEL: func.func @ifft_scale_three_levels
// CHECK-NOT: 1.250000e-01
// CHECK: %[[FIRST:.*]] = stablehlo.constant dense<{{\[}}[1.000000e+00, 1.000000e+00], [1.000000e+00, -1.000000e+00]]> : tensor<2x2xf32>
// CHECK: stablehlo.dot_general %{{.*}}, %[[FIRST]], contracting_dims = [0] x [0]
// CHECK-NOT: 1.250000e-01
// CHECK: %[[SECOND:.*]] = stablehlo.constant dense<{{\[}}[1.000000e+00, 1.000000e+00], [1.000000e+00, -1.000000e+00]]> : tensor<2x2xf32>
// CHECK: stablehlo.dot_general %{{.*}}, %[[SECOND]], contracting_dims = [1] x [0]
// CHECK-NOT: 1.250000e-01
// CHECK: %[[LAST:.*]] = stablehlo.constant dense<{{\[}}[1.250000e-01, 1.250000e-01], [1.250000e-01, -1.250000e-01]]> : tensor<2x2xf32>
// CHECK: stablehlo.dot_general %{{.*}}, %[[LAST]], contracting_dims = [2] x [0]
func.func @ifft_scale_three_levels(%x: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = IFFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
