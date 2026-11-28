// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// A roundtrip is only complete if the printed form parses back.
// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | enzymexlamlir-opt --split-input-file | FileCheck %s

// A PhysicalMesh must number its devices densely: its ids are exactly
// 0..N-1, each naming one device. Declaration order and the id stride of an
// extent-1 axis are free.

// Row-major in declaration order.
module {
  // CHECK: distributed.PhysicalMesh @row_major {{.*}} axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
  distributed.PhysicalMesh @row_major device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]
}

// -----

// The minor axis declared first.
module {
  // CHECK: distributed.PhysicalMesh @minor_first {{.*}} axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
  distributed.PhysicalMesh @minor_first device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
}

// -----

// Three axes in neither row-major nor column-major order.
module {
  // CHECK: distributed.PhysicalMesh @mixed_order {{.*}} axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
  distributed.PhysicalMesh @mixed_order device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
}

// -----

// An extent-1 axis holds no digit, so its id stride is free.
module {
  // CHECK: distributed.PhysicalMesh @extent_one_any_stride {{.*}} axes [!distributed.physical_comm_axis<1, 7>, !distributed.physical_comm_axis<2, 1>]
  distributed.PhysicalMesh @extent_one_any_stride device_target "cpu" axes [!distributed.physical_comm_axis<1, 7>, !distributed.physical_comm_axis<2, 1>]
}

// -----

// Extent-1 axes may repeat a type.
module {
  // CHECK: distributed.PhysicalMesh @repeated_extent_one {{.*}} axes [!distributed.physical_comm_axis<1, 1>, !distributed.physical_comm_axis<1, 1>, !distributed.physical_comm_axis<2, 1>]
  distributed.PhysicalMesh @repeated_extent_one device_target "cpu" axes [!distributed.physical_comm_axis<1, 1>, !distributed.physical_comm_axis<1, 1>, !distributed.physical_comm_axis<2, 1>]
}

// -----

// One device.
module {
  // CHECK: distributed.PhysicalMesh @one_device {{.*}} axes [!distributed.physical_comm_axis<1, 1>]
  distributed.PhysicalMesh @one_device device_target "cpu" axes [!distributed.physical_comm_axis<1, 1>]
}

// -----

// The largest device count the export can number.
module {
  // CHECK: distributed.PhysicalMesh @largest_device_count {{.*}} axes [!distributed.physical_comm_axis<2147483647, 1>]
  distributed.PhysicalMesh @largest_device_count device_target "cpu" axes [!distributed.physical_comm_axis<2147483647, 1>]
}

// -----

// A single axis of id stride 2 numbers its devices 0, 2.
module {
  // expected-error @+1 {{requires the axes to number devices densely as 0..N-1, but axes[0] has id stride 2, not 1, the product of the extents of the axes before it in order of id stride}}
  distributed.PhysicalMesh @gapped_single_axis device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>]
}

// -----

// Ids 0, 1, 4, 5 leave a gap above the minor axis.
module {
  // expected-error @+1 {{axes[0] has id stride 4, not 2}}
  distributed.PhysicalMesh @gapped_two_axes device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 1>]
}

// -----

// Strides 2 and 1 on extent-4 axes give two coordinates the same id.
module {
  // expected-error @+1 {{axes[0] has id stride 2, not 4}}
  distributed.PhysicalMesh @overlapping device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<4, 1>]
}

// -----

// Two axes of one type number devices with overlapping ids; the later one is
// named.
module {
  // expected-error @+1 {{axes[1] has id stride 1, not 2}}
  distributed.PhysicalMesh @repeated_type device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 1>]
}

// -----

// Id stride 0 gives every coordinate of the axis the same id.
module {
  // expected-error @+1 {{axes[0] has id stride 0, not 1}}
  distributed.PhysicalMesh @zero_id_stride device_target "cpu" axes [!distributed.physical_comm_axis<2, 0>, !distributed.physical_comm_axis<2, 1>]
}

// -----

// An axis of extent 0 would declare a mesh of no devices.
module {
  // expected-error @+1 {{requires axes[1] to have a positive extent}}
  distributed.PhysicalMesh @zero_extent device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<0, 2>]
}

// -----

// 2^31 devices, densely numbered, are one more than mhlo.num_partitions holds.
module {
  // expected-error @+1 {{requires the product of the axis extents to be at most 2147483647, the largest device count the export can number}}
  distributed.PhysicalMesh @too_many_devices device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<1073741824, 2>]
}

// -----

// Extents whose product wraps past 2^64 to 8, which these id strides would
// number densely.
module {
  // expected-error @+1 {{requires the product of the axis extents to be at most 2147483647}}
  distributed.PhysicalMesh @wrapping_device_count device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<9223372036854775810, 2>, !distributed.physical_comm_axis<2, 4>]
}
