// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block:1,base,base,base,base,base,base holdings=-,-,-,-;-,-,-,-;-,-,-,-;-,-,-,-;-,-,-,-;-,-,-,-;-,-,-,-" "--distributed-print-segment-plans=mode=price plan=block:1,base,base,base,base,base,base|-,-,-,-;-,-,-,-" %s 2>&1 >/dev/null | FileCheck %s

// A segment plan of a derivation that isn't a chain prices each term as its
// kernel, glue included, where print-general-plans prices the term alone. The
// unit is a 15x132x132 f64 add scan over its first dimension on a mesh of 16,
// held nowhere, through block:1 (5 blocks of 3, and a scan of their 5 totals).
// The kernels of the first scan and of the combine, which reads two operands,
// convert views around their terms, so they cost more than their terms alone.
// CHECK: remark: general plan:
// CHECK: term 0 scan cost [[SCAN:[0-9.]+]]{{$}}
// CHECK: term 5 scan_combine cost [[COMBINE:[0-9.]+]]{{$}}
// CHECK: segment price:
// CHECK-NOT: term 0 scan cost [[SCAN]]{{$}}
// CHECK-NOT: term 5 scan_combine cost [[COMBINE]]{{$}}
// CHECK: again:

distributed.PhysicalMesh @delta_cpu_node_16 device_target "cpu"
    axes [!distributed.physical_comm_axis<16, 1>]
    {axis_bandwidths = [2.500000000000e+10],
     axis_latencies = [2.000000000000e-06],
     launch_latency = 1.000000000000e-05,
     device_flops = 1.000000000000e+13,
     device_mem_bandwidth = 4.100000000000e+11,
     device_memory_capacity = 274877906944}
func.func @scan15_unit(%x: tensor<1x1x1xf64>) -> tensor<1x1x1xf64> {
  %l0 = distributed.DeviceLocalAxis 5 : <5>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<5><5, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 132 : <132>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<132><132, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<132>, 132, 1>)
  %l3 = distributed.DeviceLocalAxis 132 : <132>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<132><132, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<132>, 132, 1>)
  %r = distributed.DistributedKernel (%x : tensor<1x1x1xf64>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf64>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<5>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<132>, %s3 : !axis.factor_group<132>) {
  ^bb0(%arg0: tensor<15x132x132xf64>):
    %t = distributed.Term "scan"(%arg0) roles <([i, j, k])->([i, j, k]) {i=15, j=132, k=132}> params {monoid = "add"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2], [3]] : unreduced_axes = []>]>} : (tensor<15x132x132xf64>) -> tensor<15x132x132xf64>
    distributed.DistributedYield (%t : tensor<15x132x132xf64>)
  } {distributed.derivation_unit}
  return %r : tensor<1x1x1xf64>
}
