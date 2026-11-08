// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' %s | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function="derive-operators dump-operation-axes" -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=REPLAY

// A recorded choice prints and parses back unchanged.
// ROUNDTRIP: stablehlo.fft %{{.*}}length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = {{.*}}, labels = [0, 1], pieces = {{.*}}, overlaps = []>}

// An fft already carrying a choice takes it instead of selecting one: this
// string keeps both key axes entirely device-local, which selection would not
// pick, so the input and output each stay one unshardable digit.
// REPLAY: stablehlo.fft %{{.*}}, type = FFT, length = [8]{{.*}} : {{\[}}{{[^]]*}}{{\]}} {{\[}}{{[a0-9]+}}(unshardable){{\]}} {{\[}}{{[a0-9]+}}(unshardable){{\]}}
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = [[4], [8], [8]], labels = [0, 1], pieces = [[8, -1], [8, -1]], overlaps = []>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
