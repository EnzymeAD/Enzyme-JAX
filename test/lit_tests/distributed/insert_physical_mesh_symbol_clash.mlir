// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>]"' %s -verify-diagnostics
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>]"' %s | FileCheck %s

// The first RUN configures a PhysicalMesh @mesh, whose symbol the sdy.mesh
// below already defines, so insertion fails. The second RUN configures
// @physical_mesh, which is free, and inserts it beside the sdy.mesh.

// CHECK-DAG: sdy.mesh @mesh
// CHECK-DAG: distributed.PhysicalMesh @physical_mesh
// CHECK-DAG: distributed.GetPhysicalMeshAxes @physical_mesh

// expected-error @+1 {{insert-physical-mesh: symbol @mesh is already defined by 'sdy.mesh'}}
module {
  // expected-note @+1 {{defined here}}
  sdy.mesh @mesh = <["x"=4]>
}
