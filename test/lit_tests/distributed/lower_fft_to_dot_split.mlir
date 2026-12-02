// RUN: enzymexlamlir-opt --distributed-lower-fft-to-dot --mlir-elide-elementsattrs-if-larger=16 %s | FileCheck %s --check-prefix=LARGEST
// RUN: enzymexlamlir-opt --distributed-lower-fft-to-dot=split=balanced --mlir-elide-elementsattrs-if-larger=16 %s | FileCheck %s --check-prefix=BALANCED

// 2^18 takes three levels at block size 128 either way. largest-first splits
// it 128 * (128 * 16); balanced splits it nearest the cube root,
// 64 * (64 * 64).
// LARGEST-LABEL: func.func @fft_split
// LARGEST: stablehlo.reshape %{{.*}} : (tensor<2x262144xf32>) -> tensor<2x128x2048xf32>
// LARGEST: stablehlo.reshape %{{.*}} : (tensor<2x128x2048xf32>) -> tensor<2x128x128x16xf32>
// BALANCED-LABEL: func.func @fft_split
// BALANCED: stablehlo.reshape %{{.*}} : (tensor<2x262144xf32>) -> tensor<2x64x4096xf32>
// BALANCED: stablehlo.reshape %{{.*}} : (tensor<2x64x4096xf32>) -> tensor<2x64x64x64xf32>
func.func @fft_split(%x: tensor<2x262144xcomplex<f32>>) -> tensor<2x262144xcomplex<f32>> {
  %0 = stablehlo.fft %x, type = FFT, length = [262144] : (tensor<2x262144xcomplex<f32>>) -> tensor<2x262144xcomplex<f32>>
  return %0 : tensor<2x262144xcomplex<f32>>
}
