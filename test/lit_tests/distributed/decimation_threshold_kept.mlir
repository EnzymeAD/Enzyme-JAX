// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function %s | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=decimation-threshold=0 %s | FileCheck %s --check-prefix=OVERRIDE

// A module that already records a decimation threshold keeps it through
// convert-main-to-distributed-function unless the pass is given one.
// KEEP: module attributes {{{.*}}distributed.decimation_threshold = 10 : i64
// OVERRIDE: module attributes {{{.*}}distributed.decimation_threshold = 0 : i64
module attributes {distributed.decimation_threshold = 10 : i64} {
  func.func @main(%a: tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>> {
    %0 = stablehlo.fft %a, type = FFT, length = [16, 16] : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
    return %0 : tensor<16x16xcomplex<f32>>
  }
}
