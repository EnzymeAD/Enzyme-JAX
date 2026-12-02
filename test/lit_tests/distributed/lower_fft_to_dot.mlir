// RUN: enzymexlamlir-opt --split-input-file --distributed-lower-fft-to-dot --mlir-elide-elementsattrs-if-larger=16 %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-lower-fft-to-dot --mlir-elide-elementsattrs-if-larger=16 %s | FileCheck %s --check-prefix=NOFFT

// NOFFT-NOT: stablehlo.fft

// A real input at most the block size: one dense stage, 2 matmuls against
// [64 x 33] matrices, keeping only the 33 non-negative frequencies.
// CHECK-LABEL: func.func @rfft_dense
// CHECK-SAME: (%[[X:.*]]: tensor<3x64xf32>)
// CHECK: %[[RE:.*]] = stablehlo.dot_general %[[X]], %{{.*}}, contracting_dims = [1] x [0] : (tensor<3x64xf32>, tensor<64x33xf32>)
// CHECK: %[[IM:.*]] = stablehlo.dot_general %[[X]], %{{.*}}, contracting_dims = [1] x [0] : (tensor<3x64xf32>, tensor<64x33xf32>)
// CHECK-NOT: stablehlo.dot_general
// CHECK: %[[R:.*]] = stablehlo.complex %[[RE]], %[[IM]] : tensor<3x33xcomplex<f32>>
// CHECK: return %[[R]]
func.func @rfft_dense(%x: tensor<3x64xf32>) -> tensor<3x33xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = RFFT, length = [64] : (tensor<3x64xf32>) -> tensor<3x33xcomplex<f32>>
  return %0 : tensor<3x33xcomplex<f32>>
}

// -----

// A complex input at most the block size: 4 matmuls, combined as
// (a C - b S) + i (a S + b C).
// CHECK-LABEL: func.func @fft_dense
// CHECK-SAME: (%[[X:.*]]: tensor<3x64xcomplex<f32>>)
// CHECK-DAG: %[[A:.*]] = stablehlo.real %[[X]]
// CHECK-DAG: %[[B:.*]] = stablehlo.imag %[[X]]
// CHECK: %[[AC:.*]] = stablehlo.dot_general %[[A]], %[[C:[^,]*]], {{.*}} -> tensor<3x64xf32>
// CHECK: %[[BS:.*]] = stablehlo.dot_general %[[B]], %[[S:[^,]*]], {{.*}} -> tensor<3x64xf32>
// CHECK: %[[RE:.*]] = stablehlo.subtract %[[AC]], %[[BS]]
// CHECK: %[[AS:.*]] = stablehlo.dot_general %[[A]], %[[S]],
// CHECK: %[[BC:.*]] = stablehlo.dot_general %[[B]], %[[C]],
// CHECK: %[[IM:.*]] = stablehlo.add %[[AS]], %[[BC]]
// CHECK-NOT: stablehlo.dot_general
// CHECK: stablehlo.complex %[[RE]], %[[IM]] : tensor<3x64xcomplex<f32>>
func.func @fft_dense(%x: tensor<3x64xcomplex<f32>>) -> tensor<3x64xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [64] : (tensor<3x64xcomplex<f32>>) -> tensor<3x64xcomplex<f32>>
  return %0 : tensor<3x64xcomplex<f32>>
}

// -----

// Forward 4-point matrices: C[n][k] = cos(2 pi nk / 4), S[n][k] =
// -sin(2 pi nk / 4), exact at quarter turns.
// CHECK-LABEL: func.func @fft_dense_matrices
// CHECK-DAG: stablehlo.constant dense<{{\[}}[1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00], [1.000000e+00, {{-?}}0.000000e+00, -1.000000e+00, {{-?}}0.000000e+00], [1.000000e+00, -1.000000e+00, 1.000000e+00, -1.000000e+00], [1.000000e+00, {{-?}}0.000000e+00, -1.000000e+00, {{-?}}0.000000e+00]]> : tensor<4x4xf64>
// CHECK-DAG: stablehlo.constant dense<{{\[}}[{{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00], [{{-?}}0.000000e+00, -1.000000e+00, {{-?}}0.000000e+00, 1.000000e+00], [{{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00], [{{-?}}0.000000e+00, 1.000000e+00, {{-?}}0.000000e+00, -1.000000e+00]]> : tensor<4x4xf64>
func.func @fft_dense_matrices(%x: tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>> {
  %0 = stablehlo.fft %x, type = FFT, length = [4] : (tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>>
  return %0 : tensor<4xcomplex<f64>>
}

// -----

// The inverse conjugates the matrices (S = +sin) and folds 1/N into them.
// Signed zeros are incidental.
// CHECK-LABEL: func.func @ifft_dense_matrices
// CHECK-DAG: stablehlo.constant dense<{{\[}}[2.500000e-01, 2.500000e-01, 2.500000e-01, 2.500000e-01], [2.500000e-01, {{-?}}0.000000e+00, -2.500000e-01, {{-?}}0.000000e+00], [2.500000e-01, -2.500000e-01, 2.500000e-01, -2.500000e-01], [2.500000e-01, {{-?}}0.000000e+00, -2.500000e-01, {{-?}}0.000000e+00]]> : tensor<4x4xf64>
// CHECK-DAG: stablehlo.constant dense<{{\[}}[{{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00], [{{-?}}0.000000e+00, 2.500000e-01, {{-?}}0.000000e+00, -2.500000e-01], [{{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00], [{{-?}}0.000000e+00, -2.500000e-01, {{-?}}0.000000e+00, 2.500000e-01]]> : tensor<4x4xf64>
func.func @ifft_dense_matrices(%x: tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>> {
  %0 = stablehlo.fft %x, type = IFFT, length = [4] : (tensor<4xcomplex<f64>>) -> tensor<4xcomplex<f64>>
  return %0 : tensor<4xcomplex<f64>>
}

// -----

// A multi-dimensional IFFT scales every transformed dimension: 1/2 in the
// first dimension's matrices, 1/4 in the second's.
// CHECK-LABEL: func.func @ifft_two_dimensions_scales
// CHECK-DAG: stablehlo.constant dense<{{\[}}[5.000000e-01, 5.000000e-01], [5.000000e-01, -5.000000e-01]]> : tensor<2x2xf64>
// CHECK-DAG: stablehlo.constant dense<{{\[}}[2.500000e-01, 2.500000e-01, 2.500000e-01, 2.500000e-01], [2.500000e-01, {{-?}}0.000000e+00, -2.500000e-01, {{-?}}0.000000e+00], [2.500000e-01, -2.500000e-01, 2.500000e-01, -2.500000e-01], [2.500000e-01, {{-?}}0.000000e+00, -2.500000e-01, {{-?}}0.000000e+00]]> : tensor<4x4xf64>
func.func @ifft_two_dimensions_scales(%x: tensor<2x4xcomplex<f64>>) -> tensor<2x4xcomplex<f64>> {
  %0 = stablehlo.fft %x, type = IFFT, length = [2, 4] : (tensor<2x4xcomplex<f64>>) -> tensor<2x4xcomplex<f64>>
  return %0 : tensor<2x4xcomplex<f64>>
}

// -----

// 256 = 128 * 2: a dense stage over n1, one twiddle multiply, a stage over
// n2, then [k1, k2] transposed to [k2, k1] and joined.
// CHECK-LABEL: func.func @fft_four_step
// CHECK: stablehlo.reshape %{{.*}} : (tensor<3x256xf32>) -> tensor<3x128x2xf32>
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [1] x [0]{{.*}}tensor<128x128xf32>
// CHECK: %[[TWIDDLE:.*]] = stablehlo.constant {{.*}} : tensor<128x2xf32>
// CHECK: stablehlo.broadcast_in_dim %[[TWIDDLE]], dims = [1, 2] : (tensor<128x2xf32>) -> tensor<3x128x2xf32>
// CHECK-COUNT-4: stablehlo.multiply
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [2] x [0]{{.*}}tensor<2x2xf32>
// CHECK-NOT: stablehlo.dot_general
// CHECK: stablehlo.transpose %{{.*}}, dims = [0, 2, 1] : (tensor<3x128x2xf32>) -> tensor<3x2x128xf32>
// CHECK: stablehlo.reshape %{{.*}} : (tensor<3x2x128xf32>) -> tensor<3x256xf32>
// CHECK: stablehlo.complex {{.*}} : tensor<3x256xcomplex<f32>>
func.func @fft_four_step(%x: tensor<3x256xcomplex<f32>>) -> tensor<3x256xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [256] : (tensor<3x256xcomplex<f32>>) -> tensor<3x256xcomplex<f32>>
  return %0 : tensor<3x256xcomplex<f32>>
}

// -----

// An RFFT above the block size computes all 256 frequencies four-step and
// slices the 129 non-negative ones.
// CHECK-LABEL: func.func @rfft_four_step
// CHECK-COUNT-2: stablehlo.dot_general {{.*}}(tensor<3x128x2xf32>, tensor<128x128xf32>)
// CHECK: %[[RE:.*]] = stablehlo.slice %{{.*}} [0:3, 0:129]
// CHECK: %[[IM:.*]] = stablehlo.slice %{{.*}} [0:3, 0:129]
// CHECK: stablehlo.complex %[[RE]], %[[IM]] : tensor<3x129xcomplex<f32>>
func.func @rfft_four_step(%x: tensor<3x256xf32>) -> tensor<3x129xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = RFFT, length = [256] : (tensor<3x256xf32>) -> tensor<3x129xcomplex<f32>>
  return %0 : tensor<3x129xcomplex<f32>>
}

// -----

// A 2-D RFFT does its real last dimension first (2 matmuls), then the other
// one on the complex result (4 matmuls).
// CHECK-LABEL: func.func @rfft_two_dimensions
// CHECK-COUNT-2: stablehlo.dot_general {{.*}}contracting_dims = [2] x [0]{{.*}}(tensor<2x64x64xf32>, tensor<64x33xf32>)
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [1] x [0]{{.*}}(tensor<2x64x33xf32>, tensor<64x64xf32>)
// CHECK-NOT: stablehlo.dot_general
// CHECK: stablehlo.complex {{.*}} : tensor<2x64x33xcomplex<f32>>
func.func @rfft_two_dimensions(%x: tensor<2x64x64xf32>) -> tensor<2x64x33xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = RFFT, length = [64, 64] : (tensor<2x64x64xf32>) -> tensor<2x64x33xcomplex<f32>>
  return %0 : tensor<2x64x33xcomplex<f32>>
}

// -----

// An IRFFT at most the block size: 2 matmuls against half-spectrum
// [33 x 64] matrices, and a real result with no stablehlo.complex.
// CHECK-LABEL: func.func @irfft_dense
// CHECK-COUNT-2: stablehlo.dot_general {{.*}}(tensor<3x33xf64>, tensor<33x64xf64>) -> tensor<3x64xf64>
// CHECK-NOT: stablehlo.dot_general
// CHECK: %[[R:.*]] = stablehlo.subtract
// CHECK-NOT: stablehlo.complex
// CHECK: return %[[R]] : tensor<3x64xf64>
func.func @irfft_dense(%x: tensor<3x33xcomplex<f64>>) -> tensor<3x64xf64> {
  %0 = stablehlo.fft %x, type = IRFFT, length = [64] : (tensor<3x33xcomplex<f64>>) -> tensor<3x64xf64>
  return %0 : tensor<3x64xf64>
}

// -----

// IRFFT half-spectrum matrices for length 4, times 1/4: frequency 1 counts
// twice (it stands for frequency 3 too); DC and Nyquist count once and their
// imaginary parts drop out (zero sine rows).
// CHECK-LABEL: func.func @irfft_dense_matrices
// CHECK-DAG: stablehlo.constant dense<{{\[}}[2.500000e-01, 2.500000e-01, 2.500000e-01, 2.500000e-01], [5.000000e-01, {{-?}}0.000000e+00, -5.000000e-01, {{-?}}0.000000e+00], [2.500000e-01, -2.500000e-01, 2.500000e-01, -2.500000e-01]]> : tensor<3x4xf64>
// CHECK-DAG: stablehlo.constant dense<{{\[}}[{{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00], [{{-?}}0.000000e+00, 5.000000e-01, {{-?}}0.000000e+00, -5.000000e-01], [{{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00, {{-?}}0.000000e+00]]> : tensor<3x4xf64>
func.func @irfft_dense_matrices(%x: tensor<3xcomplex<f64>>) -> tensor<4xf64> {
  %0 = stablehlo.fft %x, type = IRFFT, length = [4] : (tensor<3xcomplex<f64>>) -> tensor<4xf64>
  return %0 : tensor<4xf64>
}

// -----

// An IRFFT above the block size extends the half spectrum (frequencies 1..127
// mirrored, the imaginary half negated) and runs the complex inverse; its
// imaginary half is dead and removed, so the last stage keeps 2 matmuls.
// CHECK-LABEL: func.func @irfft_four_step
// CHECK-DAG: %[[A:.*]] = stablehlo.real
// CHECK-DAG: %[[B:.*]] = stablehlo.imag
// CHECK: %[[AM:.*]] = stablehlo.slice %[[A]] [0:3, 1:128]
// CHECK: %[[AR:.*]] = stablehlo.reverse %[[AM]], dims = [1]
// CHECK: %[[BM:.*]] = stablehlo.slice %[[B]] [0:3, 1:128]
// CHECK: %[[BR:.*]] = stablehlo.reverse %[[BM]], dims = [1]
// CHECK: %[[BN:.*]] = stablehlo.negate %[[BR]]
// CHECK: stablehlo.concatenate %[[A]], %[[AR]], dim = 1 : (tensor<3x129xf32>, tensor<3x127xf32>) -> tensor<3x256xf32>
// CHECK: stablehlo.concatenate %[[B]], %[[BN]], dim = 1
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}tensor<128x128xf32>
// CHECK-COUNT-2: stablehlo.dot_general {{.*}}tensor<2x2xf32>
// CHECK-NOT: stablehlo.dot_general
// CHECK-NOT: stablehlo.complex
// CHECK: return %{{.*}} : tensor<3x256xf32>
func.func @irfft_four_step(%x: tensor<3x129xcomplex<f32>>) -> tensor<3x256xf32> {
  %0 = stablehlo.fft %x, type = IRFFT, length = [256] : (tensor<3x129xcomplex<f32>>) -> tensor<3x256xf32>
  return %0 : tensor<3x256xf32>
}

// -----

// An odd IRFFT has no Nyquist frequency: 5 half-spectrum rows for length 9.
// CHECK-LABEL: func.func @irfft_dense_odd
// CHECK-COUNT-2: stablehlo.dot_general {{.*}}(tensor<3x5xf32>, tensor<5x9xf32>) -> tensor<3x9xf32>
// CHECK-NOT: stablehlo.dot_general
func.func @irfft_dense_odd(%x: tensor<3x5xcomplex<f32>>) -> tensor<3x9xf32> {
  %0 = stablehlo.fft %x, type = IRFFT, length = [9] : (tensor<3x5xcomplex<f32>>) -> tensor<3x9xf32>
  return %0 : tensor<3x9xf32>
}

// -----

// An odd IRFFT above the block size mirrors every frequency but 0:
// 135 = 68 + 67.
// CHECK-LABEL: func.func @irfft_four_step_odd
// CHECK: stablehlo.slice %{{.*}} [0:3, 1:68]
// CHECK: stablehlo.concatenate {{.*}} : (tensor<3x68xf32>, tensor<3x67xf32>) -> tensor<3x135xf32>
func.func @irfft_four_step_odd(%x: tensor<3x68xcomplex<f32>>) -> tensor<3x135xf32> {
  %0 = stablehlo.fft %x, type = IRFFT, length = [135] : (tensor<3x68xcomplex<f32>>) -> tensor<3x135xf32>
  return %0 : tensor<3x135xf32>
}

// -----

// A transformed dimension that is not last: each matmul's output dimension
// is transposed back into the transformed dimension's place.
// CHECK-LABEL: func.func @ifft_inner_dimension
// CHECK: %[[P:.*]] = stablehlo.dot_general %{{.*}}, contracting_dims = [0] x [0]{{.*}}(tensor<64x5xf32>, tensor<64x64xf32>) -> tensor<5x64xf32>
// CHECK: stablehlo.transpose %[[P]], dims = [1, 0] : (tensor<5x64xf32>) -> tensor<64x5xf32>
// CHECK-COUNT-3: stablehlo.dot_general {{.*}}contracting_dims = [0] x [0]
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [1] x [0]{{.*}}(tensor<64x5xf32>, tensor<5x5xf32>) -> tensor<64x5xf32>
// CHECK-NOT: stablehlo.dot_general
func.func @ifft_inner_dimension(%x: tensor<64x5xcomplex<f32>>) -> tensor<64x5xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = IFFT, length = [64, 5] : (tensor<64x5xcomplex<f32>>) -> tensor<64x5xcomplex<f32>>
  return %0 : tensor<64x5xcomplex<f32>>
}

// -----

// 2^18 with ten batch dimensions of 2 (rank 11): three levels,
// 262144 = 128 * (128 * 16), every batch dimension free in every matmul.
// CHECK-LABEL: func.func @fft_three_levels_rank11
// CHECK: stablehlo.reshape %{{.*}} -> tensor<2x2x2x2x2x2x2x2x2x2x128x2048xf32>
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [10] x [0]{{.*}}tensor<128x128xf32>
// CHECK: stablehlo.constant {{.*}} : tensor<128x2048xf32>
// CHECK: stablehlo.reshape %{{.*}} -> tensor<2x2x2x2x2x2x2x2x2x2x128x128x16xf32>
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [11] x [0]{{.*}}tensor<128x128xf32>
// CHECK: stablehlo.constant {{.*}} : tensor<128x16xf32>
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [12] x [0]{{.*}}tensor<16x16xf32>
// CHECK-NOT: stablehlo.dot_general
// CHECK: stablehlo.reshape %{{.*}} : (tensor<2x2x2x2x2x2x2x2x2x2x128x16x128xf32>) -> tensor<2x2x2x2x2x2x2x2x2x2x128x2048xf32>
// CHECK: stablehlo.reshape %{{.*}} : (tensor<2x2x2x2x2x2x2x2x2x2x2048x128xf32>) -> tensor<2x2x2x2x2x2x2x2x2x2x262144xf32>
func.func @fft_three_levels_rank11(%x: tensor<2x2x2x2x2x2x2x2x2x2x262144xcomplex<f32>>) -> tensor<2x2x2x2x2x2x2x2x2x2x262144xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [262144] : (tensor<2x2x2x2x2x2x2x2x2x2x262144xcomplex<f32>>) -> tensor<2x2x2x2x2x2x2x2x2x2x262144xcomplex<f32>>
  return %0 : tensor<2x2x2x2x2x2x2x2x2x2x262144xcomplex<f32>>
}

// -----

// 2^19 with eleven batch dimensions of 2 (rank 12): 524288 = 128 * (128 * 32).
// CHECK-LABEL: func.func @fft_three_levels_rank12
// CHECK: stablehlo.reshape %{{.*}} -> tensor<2x2x2x2x2x2x2x2x2x2x2x128x4096xf32>
// CHECK: stablehlo.reshape %{{.*}} -> tensor<2x2x2x2x2x2x2x2x2x2x2x128x128x32xf32>
// CHECK-COUNT-4: stablehlo.dot_general {{.*}}contracting_dims = [13] x [0]{{.*}}tensor<32x32xf32>
// CHECK-NOT: stablehlo.dot_general
// CHECK: stablehlo.reshape %{{.*}} -> tensor<2x2x2x2x2x2x2x2x2x2x2x524288xf32>
func.func @fft_three_levels_rank12(%x: tensor<2x2x2x2x2x2x2x2x2x2x2x524288xcomplex<f32>>) -> tensor<2x2x2x2x2x2x2x2x2x2x2x524288xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [524288] : (tensor<2x2x2x2x2x2x2x2x2x2x2x524288xcomplex<f32>>) -> tensor<2x2x2x2x2x2x2x2x2x2x2x524288xcomplex<f32>>
  return %0 : tensor<2x2x2x2x2x2x2x2x2x2x2x524288xcomplex<f32>>
}

// -----

// An fft outside any function is lowered too.
// CHECK-LABEL: module @fft_outside_function
// CHECK-COUNT-4: stablehlo.dot_general
// CHECK: stablehlo.complex {{.*}} : tensor<4xcomplex<f32>>
module @fft_outside_function {
  %x = stablehlo.constant dense<(1.0, 0.0)> : tensor<4xcomplex<f32>>
  %0 = stablehlo.fft %x, type = FFT, length = [4] : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
}
