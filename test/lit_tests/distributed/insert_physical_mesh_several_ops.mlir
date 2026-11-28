// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @gapped device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>] distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' %s -verify-diagnostics

// The configuration must be exactly one PhysicalMesh. Here a valid mesh
// follows a gapped one, which would otherwise be inserted unchecked.

// expected-error @+1 {{insert-physical-mesh: configuration was not exactly a PhysicalMeshOp}}
module {
}
