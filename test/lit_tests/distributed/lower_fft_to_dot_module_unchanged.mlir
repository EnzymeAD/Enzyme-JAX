// RUN: not enzymexlamlir-opt --mlir-print-ir-after-failure --distributed-lower-fft-to-dot %s 2>&1 | FileCheck %s

// Every fft is checked before any is rewritten: the ffts of @supported and
// of the module itself are left alone because @negative_unsupported holds a
// length the pass rejects.
// CHECK: error: fft length 262 has the prime factor 131
// CHECK: IR Dump After LowerFftToDotPass Failed
// CHECK-LABEL: func.func @supported
// CHECK-NEXT: stablehlo.fft
// CHECK-LABEL: func.func @negative_unsupported
// CHECK-NEXT: stablehlo.fft
// CHECK: stablehlo.fft {{.*}} : (tensor<4xcomplex<f32>>)
func.func @supported(%x: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

func.func @negative_unsupported(%x: tensor<4x262xcomplex<f32>>) -> tensor<4x262xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [262] : (tensor<4x262xcomplex<f32>>) -> tensor<4x262xcomplex<f32>>
  return %0 : tensor<4x262xcomplex<f32>>
}

%x = stablehlo.constant dense<(1.0, 0.0)> : tensor<4xcomplex<f32>>
%0 = stablehlo.fft %x, type = FFT, length = [4] : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
