// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="frontier=true unit-query=true binding=1,0,1" %s 2>&1 >/dev/null | FileCheck %s

// With `unit-query`, each op is read as a derivation unit at its contract. The
// output gives the explore key, the contract mesh digit of each key digit, the
// physical axis of each key digit, the unit's batch volume, and the frontier
// plan the lookup picks. The output format is documented on PrintExplorePass in
// Passes.td. With `binding` equal to the query's binding, that plan's U at the
// binding equals the lookup price. The check compares prices for equality and
// pins no values.

// A 16-point dft on a mesh whose second physical axis has four devices. The
// mesh digit on the first axis is idle and sorts first in the key; the digit
// that holds the lower input stride is the contract's last, so the key's digit
// order is not the contract's. Axis 0 and axis 1 prices differ, so a wrong map
// shows in the price.
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: mesh digit 0: extent 2 in none out none
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@2 out 1:2@4
// CHECK-NEXT: mesh digit 2: extent 2 in 0:2@4 out 1:2@2
// CHECK: unit query
// CHECK-NEXT: mesh digit map [1 0 2]
// CHECK-NEXT: binding [1 0 1]
// CHECK-NEXT: volume batch 1
// CHECK-NEXT: lookup: plan [[BEST:[0-9]+]] price [[PRICE:[0-9.e+-]+]]
// CHECK: frontier {{[1-4]}}
// CHECK: plan [[BEST]]:
// CHECK: U at binding [1 0 1]: [[PRICE]]

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh8 device_target "cpu" axes [!p0, !p1]
func.func @unit_fft16_idle_digit(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh8, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64>, array<i64: 0, 2>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A 16-point dft whose contract digits are already in key order, so the map is
// the identity and the binding follows the digits' axes.
// CHECK: unit query
// CHECK-NEXT: mesh digit map [0 1 2]
// CHECK-NEXT: binding [0 1 1]
// CHECK-NEXT: volume batch 1
// CHECK-NEXT: lookup: plan {{[0-9]+}} price {{[0-9.e+-]+}}

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh8 device_target "cpu" axes [!p0, !p1]
func.func @unit_fft16_identity_map(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh8, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 1>, array<i64: 0, 2>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
