// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --convert-main-to-distributed-function=derive-operators --verify-diagnostics %s

// A well-formed recorded choice can still not suit its operator. The analysis
// rejects it, and the conversion reports that it has no analysis.

// The refined extents must multiply to each axis of the operator: this fft's
// input axis is 8.
// expected-error@below {{failed to build module-scoped main logical axis analysis}}
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-error@+1 {{axes do not refine this operator's axes}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4], [4], [8]], labels = [0, 1], pieces = [[8, -1], [8, -1]], overlaps = []>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// The string must have a label for every key axis, with its full extent.
// expected-error@below {{failed to build module-scoped main logical axis analysis}}
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-error@+1 {{string does not fit this operator's key axes}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4], [8], [8]], labels = [0], pieces = [[8, -1]], overlaps = []>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// A well-formed string is replayed only if the operator can derive it. This
// one makes the fft's input and output digits one class, as an elementwise
// operator's would be.
// expected-error@below {{failed to build module-scoped main logical axis analysis}}
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-error@+1 {{string is not derivable for this operator}}
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4], [8], [8]], labels = [0, 1], pieces = [[8, 0], [8, 0]], overlaps = []>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
