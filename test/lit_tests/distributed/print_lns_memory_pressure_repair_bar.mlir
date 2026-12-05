// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 remove=0@0 memory-capacity=300000 repair=pressure" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BARRED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,2 binding=0 remove=0@0 memory-capacity=300000 repair=pressure" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BARRED_AXIS

// The bar of the plan search's pressure repair (distributed-print-plan-digits
// repair=pressure): its first relief may not seat an axis `remove` took a
// digit from, in any group. On 2x2 devices (two mesh digits of prime 2) at a
// capacity of 300000 bytes. One program: a (256x256, axes 0 and 1, conflicting)
// is negated into n, 262144 bytes each at every point, and b (256, axis 2) into
// m. Either digit of axis 0 or of axis 1 halves a and n, so both cover the
// peak. Each check prefix is one case.

// pressure_repair_barred: [2:{0}] fits. Unbarred, relief of [] seats axis 0
// again (relieve=true gives `place 0:2 in new`), which rebuilds the parent.
// Barred from axis 0, it covers the peak with axis 1 instead.
// BARRED: remark: repair pressure draft [] aim 300000 barred [0]
// BARRED-NEXT: place 1:2 in new relief {{[0-9]+}}
// BARRED: fits

// pressure_repair_barred_axis: [2:{0,2}] less axis 0 keeps group 0 for axis 2,
// and the second mesh digit is free. Unbarred, relief seats axis 0 back in
// group 0. The bar covers axis 0 in every group, so relief seats axis 1;
// axis 0 in a new group would give the same plan up to the binding.
// BARRED_AXIS: remark: repair pressure draft [2:{2}] aim 300000 barred [0]
// BARRED_AXIS-NEXT: place 1:2 in 0 relief {{[0-9]+}}
// BARRED_AXIS-NOT: place 0:2
// BARRED_AXIS: fits
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<256x256xf32>, %b: tensor<256xf32>) -> (tensor<256x256xf32>, tensor<256xf32>) {
    %n = stablehlo.negate %a : tensor<256x256xf32>
    %m = stablehlo.negate %b : tensor<256xf32>
    return %n, %m : tensor<256x256xf32>, tensor<256xf32>
  }
}
