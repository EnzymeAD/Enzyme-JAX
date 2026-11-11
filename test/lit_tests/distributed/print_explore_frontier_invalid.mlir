// RUN: not enzymexlamlir-opt --distributed-print-explore="frontier=true frontier-size=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SIZE
// RUN: not enzymexlamlir-opt --distributed-print-explore="frontier=true batch=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BATCH
// RUN: not enzymexlamlir-opt --distributed-print-explore="frontier=true batch=4294967297" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BATCH
// RUN: not enzymexlamlir-opt --distributed-print-explore="frontier=true binding=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=COUNT
// RUN: not enzymexlamlir-opt --distributed-print-explore="frontier=true binding=0,5" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=AXIS
// RUN: not enzymexlamlir-opt --distributed-print-explore="frontier=true binding=0,0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ROOM

// Each bad option value is an error at the op or module; a binding that does
// not fit the key's mesh digits on the mesh's axes is named as such.
// SIZE: error: frontier-size must be at least 1
// BATCH: error: batch must be between 1 and 2^32
// COUNT: error: binding names 1 mesh digits but the key has 2
// AXIS: error: binding names physical axis 5 but the mesh has 2
// ROOM: error: binding puts mesh digit 1 on physical axis 0, which has no room left for its extent 2
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_bad_binding(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
