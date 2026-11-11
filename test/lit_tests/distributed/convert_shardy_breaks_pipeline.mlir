// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --shardy-to-distributed-pipeline="dump-value-axes=true whole-program=true" %s 2>&1 | FileCheck %s --check-prefix=DROP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --shardy-to-distributed-pipeline="dump-value-axes=true whole-program=true convert-shardy-breaks=true" %s 2>&1 | FileCheck %s --check-prefix=BREAK
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --shardy-to-distributed-pipeline="dump-value-axes=true convert-shardy-breaks=true" %s 2>&1 | FileCheck %s --check-prefix=FROZEN

// A reshard of %x changing dimension 1 sits between two uses that nothing
// else ties together: the exponential reads %x, the negate reads the reshard.

// Without the option the reshard is dropped, so both uses share %x's axes and
// no collective is needed.
// DROP: ===== Logical Axes per Value =====
// DROP-NEXT: %arg0 : {{\[}}[[T:%[0-9]+]]{{\]}} {{\[}}[[D:%[0-9]+]]{{\]}}
// DROP-COUNT-4: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[D]]{{\]}}
// DROP-NEXT: ===== End Logical Axes per Value =====
// DROP-NOT: distributed.Collective

// With the option the reshard becomes a reshard point breaking dimension 1:
// dimension 0 keeps %x's axis, dimension 1 takes a new one and a collective
// moves between them.
// BREAK: ===== Logical Axes per Value =====
// BREAK-NEXT: %arg0 : {{\[}}[[T:%[0-9]+]]{{\]}} {{\[}}[[D:%[0-9]+]]{{\]}}
// BREAK-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[D]]{{\]}}
// BREAK-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[B:%[0-9]+]]{{\]}}
// BREAK-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[B]]{{\]}}
// BREAK-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[D]]{{\]}}
// BREAK-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[B]]{{\]}}
// BREAK-NEXT: ===== End Logical Axes per Value =====
// BREAK: distributed.Collective

// With the freeze, %x reaches its uses through the freeze's reshard point,
// which breaks every dimension. The converted reshard still breaks only
// dimension 1, so the two uses differ only there and each takes its own
// collective from the pinned argument.
// FROZEN: ===== Logical Axes per Value =====
// FROZEN-NEXT: %arg0 :
// FROZEN-NEXT: %{{[0-9]+}} :
// FROZEN-NEXT: %{{[0-9]+}} : {{\[}}[[T:%[0-9]+]]{{\]}} {{\[}}[[D:%[0-9]+]]{{\]}}
// FROZEN-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[D]]{{\]}}
// FROZEN-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[B:%[0-9]+]]{{\]}}
// FROZEN-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[B]]{{\]}}
// FROZEN-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[D]]{{\]}}
// FROZEN-NEXT: %{{[0-9]+}} : {{\[}}[[T]]{{\]}} {{\[}}[[B]]{{\]}}
// FROZEN-NEXT: ===== End Logical Axes per Value =====
// FROZEN-COUNT-2: distributed.Collective
// FROZEN-NOT: distributed.Collective
module {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  func.func @main(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
    %e = stablehlo.exponential %x : tensor<8x8xf32>
    %r = sdy.reshard %x <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
    %n = stablehlo.negate %r : tensor<8x8xf32>
    return %e, %n : tensor<8x8xf32>, tensor<8x8xf32>
  }
}
