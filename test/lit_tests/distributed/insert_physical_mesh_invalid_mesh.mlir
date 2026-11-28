// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 1>]"' %s -verify-diagnostics
// RUN: enzymexlamlir-opt --verify-each=false --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 1>]"' %s -verify-diagnostics
// RUN: not enzymexlamlir-opt --mlir-print-ir-after-failure --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 1>]"' %s 2>&1 | FileCheck %s

// A configured mesh that doesn't number its devices densely (ids 0, 1, 4, 5)
// fails the pass itself, even with --verify-each=false, and leaves the module
// untouched.

// CHECK: IR Dump After InsertPhysicalMeshPass Failed{{.*}}//----- //
// CHECK-NEXT: module {
// CHECK-NEXT: }

// expected-error @+1 {{insert-physical-mesh: the configured mesh is invalid: 'distributed.PhysicalMesh' op requires the axes to number devices densely as 0..N-1, but axes[0] has id stride 4, not 2}}
module {
}
