// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-lower-fft-to-dot %s -o /dev/null

// A length with a prime factor above the block size (262 = 2 * 131) needs
// Bluestein or Rader, which the pass does not implement.
func.func @negative_prime_factor_above_block(%x: tensor<4x262xcomplex<f32>>) -> tensor<4x262xcomplex<f32>> {
  // expected-error @below {{fft length 262 has the prime factor 131, above the block size 128}}
  %0 = stablehlo.fft %x, type = FFT, length = [262] : (tensor<4x262xcomplex<f32>>) -> tensor<4x262xcomplex<f32>>
  return %0 : tensor<4x262xcomplex<f32>>
}

// -----

// A repeated unsupported length is reported once per fft.
func.func @negative_prime_factor_repeated(%x: tensor<262x262xcomplex<f32>>) -> tensor<262x262xcomplex<f32>> {
  // expected-error @below {{fft length 262 has the prime factor 131}}
  %0 = stablehlo.fft %x, type = FFT, length = [262, 262] : (tensor<262x262xcomplex<f32>>) -> tensor<262x262xcomplex<f32>>
  return %0 : tensor<262x262xcomplex<f32>>
}

// -----

// The matmuls, reshapes and constants need static shapes.
func.func @negative_dynamic_batch(%x: tensor<?x256xcomplex<f32>>) -> tensor<?x256xcomplex<f32>> {
  // expected-error @below {{fft with a dynamic shape: the matmuls need static shapes}}
  %0 = stablehlo.fft %x, type = FFT, length = [256] : (tensor<?x256xcomplex<f32>>) -> tensor<?x256xcomplex<f32>>
  return %0 : tensor<?x256xcomplex<f32>>
}

// -----

// The constants are built in f32 or f64 only.
func.func @negative_f16(%x: tensor<3x8xcomplex<f16>>) -> tensor<3x8xcomplex<f16>> {
  // expected-error @below {{fft over 'f16': the constants are built in f32 or f64 only}}
  %0 = stablehlo.fft %x, type = FFT, length = [8] : (tensor<3x8xcomplex<f16>>) -> tensor<3x8xcomplex<f16>>
  return %0 : tensor<3x8xcomplex<f16>>
}

// -----

// The same for a real bf16 input.
func.func @negative_bf16_rfft(%x: tensor<3x8xbf16>) -> tensor<3x5xcomplex<bf16>> {
  // expected-error @below {{fft over 'bf16': the constants are built in f32 or f64 only}}
  %0 = stablehlo.fft %x, type = RFFT, length = [8] : (tensor<3x8xbf16>) -> tensor<3x5xcomplex<bf16>>
  return %0 : tensor<3x5xcomplex<bf16>>
}

// -----

// The verifier lets an FFT's operand dimensions differ from fft_length; the
// matrices would not fit them.
func.func @negative_length_mismatch(%x: tensor<3x8xcomplex<f32>>) -> tensor<3x8xcomplex<f32>> {
  // expected-error @below {{fft operand dimensions [8] differ from fft_length [4]}}
  %0 = stablehlo.fft %x, type = FFT, length = [4] : (tensor<3x8xcomplex<f32>>) -> tensor<3x8xcomplex<f32>>
  return %0 : tensor<3x8xcomplex<f32>>
}

// -----

// An empty transform has no matrix.
func.func @negative_empty_length(%x: tensor<3x0xcomplex<f32>>) -> tensor<3x0xcomplex<f32>> {
  // expected-error @below {{fft length 0 has no points to transform}}
  %0 = stablehlo.fft %x, type = FFT, length = [0] : (tensor<3x0xcomplex<f32>>) -> tensor<3x0xcomplex<f32>>
  return %0 : tensor<3x0xcomplex<f32>>
}

// -----

// An fft outside any function is checked too.
module @negative_outside_function {
  %x = stablehlo.constant dense<(1.0, 0.0)> : tensor<262xcomplex<f32>>
  // expected-error @below {{fft length 262 has the prime factor 131}}
  %0 = stablehlo.fft %x, type = FFT, length = [262] : (tensor<262xcomplex<f32>>) -> tensor<262xcomplex<f32>>
}
