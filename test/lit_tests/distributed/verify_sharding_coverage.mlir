// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --convert-main-to-distributed-function="derive-operators verify-sharding-coverage" -verify-diagnostics %s

// A derived fft: its argument's digits are free, which admit more than any
// string of the fft (each has a device-local digit), so the choice tightens.
// The final-state check stays silent.
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-remark @below {{operator choice tightened the incoming state}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// A concatenate cannot shard its concatenated dimension, so its string keeps
// that axis device-local, while the free argument digits on it are shardable.
func.func @main(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<4x4xf32> {
  // expected-remark @below {{operator choice tightened the incoming state}}
  %0 = stablehlo.concatenate %a, %b, dim = 0 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

// An elementwise chain accepts whatever digits its neighbours bring, so no
// choice tightens and no diagnostic is emitted.
func.func @main(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %xt = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %sum = stablehlo.add %x, %xt : tensor<4x4xf32>
  return %sum : tensor<4x4xf32>
}
