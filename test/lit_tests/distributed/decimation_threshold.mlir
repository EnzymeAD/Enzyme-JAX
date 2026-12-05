// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=decimation-threshold=10 --distributed-print-derivations %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SHARED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=decimation-threshold=0 --distributed-print-derivations=decimation-threshold=10 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=APART
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=decimation-threshold=10 %s | FileCheck %s --check-prefix=RECORD
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function %s | FileCheck %s --check-prefix=DEFAULT

// convert-main-to-distributed-function records its decimation-threshold on the
// module, its default when not given, and propagation derives each operator's tree at
// the stride that threshold picks: here a 16x16 fft's at stride 2, keeping 7
// of its 23 block choices at the root. distributed-print-derivations, reading
// the module's threshold, finds the set propagation derived. Under threshold
// 0 propagation derives the undecimated tree, a different key, so the print
// pass at threshold 10 derives its own. (convert needs the function to be
// @main.)
// RECORD: module attributes {{{.*}}distributed.decimation_threshold = 10 : i64
// DEFAULT: module attributes {{{.*}}distributed.decimation_threshold = 256 : i64
// SHARED: remark: derivations of dft {{.*}} (stride 2: 7 of 23 choices) (cached)
// APART: remark: derivations of dft {{.*}} (stride 2: 7 of 23 choices){{$}}
func.func @main(%a: tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16, 16] : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
  return %0 : tensor<16x16xcomplex<f32>>
}
