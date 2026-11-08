// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --convert-main-to-distributed-function=derive-operators %s | FileCheck %s --check-prefix=WRITE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --convert-main-to-distributed-function="derive-operators dump-operation-axes" -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=AGREE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --convert-main-to-distributed-function=derive-operators --materialize-distributed-collectives=dump-operation-axes -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=AGREE

// An operator axis of extent 1 is recorded as the single extent 1 and replayed
// as the same axis, so the axes of the other pieces keep their numbers. The
// choice is written and the later build agrees with the first.

// A batch dimension of size 1.
// WRITE: stablehlo.fft %{{.*}}, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = {{\[}}[1], [8], [8]]
// AGREE: stablehlo.fft %{{.*}}, type = FFT, length = [8]{{.*}} : {{\[}}] {{\[}}{{[^]]*}}(unshardable), {{[^]]*}}, {{[^]]*}}{{\]}} {{\[}}{{[^]]*}}(unshardable), {{[^]]*}}{{\]}}
func.func @main(%a: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
  return %0 : tensor<1x8xcomplex<f32>>
}

// -----

// A transformed dimension of size 1 between the batch and the 8-point one.
// WRITE: stablehlo.fft %{{.*}}, type = FFT, length = [1, 8] {distributed.sharding_choice = #distributed.sharding_choice<axes = {{\[}}[4], [1], [8], [1], [8]]
// AGREE: stablehlo.fft %{{.*}}, type = FFT, length = [1, 8]{{.*}} : {{\[}}{{[^]]+}}{{\]}} {{\[}}] {{\[}}{{[^]]*}}(unshardable), {{[^]]*}}, {{[^]]*}}{{\]}} {{\[}}] {{\[}}{{[^]]*}}(unshardable), {{[^]]*}}{{\]}}
func.func @main(%a: tensor<4x1x8xcomplex<f32>>) -> tensor<4x1x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [1, 8] : (tensor<4x1x8xcomplex<f32>>) -> tensor<4x1x8xcomplex<f32>>
  return %0 : tensor<4x1x8xcomplex<f32>>
}
