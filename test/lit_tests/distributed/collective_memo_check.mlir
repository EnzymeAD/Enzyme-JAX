// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-atomize-collectives --distributed-check-collective-memo=report-all=true %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-check-collective-memo=tolerance=-1 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MISMATCH

// The collective memo prices each collective at its mesh's own parameters as
// the decomposer does: plan= is the exact decomposer's chain duration, memo=
// the memo's price from a frontier built at other bindings (frontier class) or
// from the greedy orderer at this one (greedy class). Every case here agrees.
// Without report-all only a collective whose relative error exceeds the
// tolerance is reported; a negative tolerance reports all of them as
// mismatches, which shows the remark.
// MISMATCH-COUNT-6: check-collective-memo: mismatch key=

// Frontier class: two tile-to-tile digits on a fast and a slow axis.
// CHECK: class=frontier plan=[[PLAN:[0-9]+]] memo=[[PLAN]] relative-error=0.000000
module @c0 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [3.000000e+11, 2.000000e+10], axis_latencies = [2.000000e-06, 1.000000e-05], launch_latency = 4.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<4096xi8> 0
  %to0 = axis.getaxis tensor<4096xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<4096xi8>, 0> <2, 2048>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 2, 2048>)
  %f9 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<4096xi8>, 0> <2, 1024>
  %lhs11 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rhs12 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 2, 1024>)
  %f13 = axis.factor %ti0 : !axis.shape_axis<tensor<4096xi8>, 0> <2, 2048>
  %f14 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %lhs15 = axis.product (%f13 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 2, 2048>)
  %rhs16 = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f17 = axis.factor %ti0 : !axis.shape_axis<tensor<4096xi8>, 0> <2, 1024>
  %f18 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs19 = axis.product (%f17 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 2, 1024>)
  %rhs20 = axis.product (%f18 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f23 = axis.factor %ti0 : !axis.shape_axis<tensor<4096xi8>, 0> <1024, 1>
  %lhs21 = axis.product (%f23 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 1024, 1>)
  %f24 = axis.factor %to0 : !axis.shape_axis<tensor<4096xi8>, 0> <1024, 1>
  %rhs22 = axis.product (%f24 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 1024, 1>)
  %map = axis.map %lhs7, %lhs11, %lhs15, %lhs19, %lhs21 to %rhs8, %rhs12, %rhs16, %rhs20, %rhs22 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<1024>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<1024>]
  %in = tensor.empty() : tensor<4096xi8>
  %h = distributed.Collective %in : tensor<4096xi8> on %mesh_in : !axis.factor_group<4> to tensor<4096xi8> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4096xi8>> -> tensor<4096xi8>
}
// -----

// Frontier class: a mesh-coupled path, half-split or path closure by the binding.
// CHECK: class=frontier plan=[[PLAN:[0-9]+]] memo=[[PLAN]] relative-error=0.000000
module @c1 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [3.000000e+11, 2.000000e+10, 8.000000e+10], axis_latencies = [2.000000e-06, 1.000000e-05, 5.000000e-06], launch_latency = 4.000000e-06}
  func.func @main() { return }
  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<2048xi8> 0
  %to0 = axis.getaxis tensor<2048xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %lhs9 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %rhs10 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f11 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f12 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs13 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %rhs14 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f15 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f16 = axis.factor %to0 : !axis.shape_axis<tensor<2048xi8>, 0> <2, 1024>
  %lhs17 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rhs18 = axis.product (%f16 : !axis.axis_factor<!axis.shape_axis<tensor<2048xi8>, 0>, 2, 1024>)
  %f19 = axis.factor %ti0 : !axis.shape_axis<tensor<2048xi8>, 0> <2, 1024>
  %f20 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %lhs21 = axis.product (%f19 : !axis.axis_factor<!axis.shape_axis<tensor<2048xi8>, 0>, 2, 1024>)
  %rhs22 = axis.product (%f20 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f25 = axis.factor %ti0 : !axis.shape_axis<tensor<2048xi8>, 0> <1024, 1>
  %lhs23 = axis.product (%f25 : !axis.axis_factor<!axis.shape_axis<tensor<2048xi8>, 0>, 1024, 1>)
  %f26 = axis.factor %to0 : !axis.shape_axis<tensor<2048xi8>, 0> <1024, 1>
  %rhs24 = axis.product (%f26 : !axis.axis_factor<!axis.shape_axis<tensor<2048xi8>, 0>, 1024, 1>)
  %map = axis.map %lhs9, %lhs13, %lhs17, %lhs21, %lhs23 to %rhs10, %rhs14, %rhs18, %rhs22, %rhs24 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<1024>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<1024>]
  %in = tensor.empty() : tensor<2048xi8>
  %h = distributed.Collective %in : tensor<2048xi8> on %mesh_in : !axis.factor_group<8> to tensor<2048xi8> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2048xi8>> -> tensor<2048xi8>
}
// -----

// Frontier class: a permute cycle across three axes.
// CHECK: class=frontier plan=[[PLAN:[0-9]+]] memo=[[PLAN]] relative-error=0.000000
module @c2 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [3.000000e+11, 2.000000e+10, 8.000000e+10], axis_latencies = [2.000000e-06, 1.000000e-05, 5.000000e-06], launch_latency = 4.000000e-06}
  func.func @main() { return }
  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<64xi8> 0
  %to0 = axis.getaxis tensor<64xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %lhs9 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %rhs10 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f11 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f12 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs13 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %rhs14 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f15 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f16 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %lhs17 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rhs18 = axis.product (%f16 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f21 = axis.factor %ti0 : !axis.shape_axis<tensor<64xi8>, 0> <64, 1>
  %lhs19 = axis.product (%f21 : !axis.axis_factor<!axis.shape_axis<tensor<64xi8>, 0>, 64, 1>)
  %f22 = axis.factor %to0 : !axis.shape_axis<tensor<64xi8>, 0> <64, 1>
  %rhs20 = axis.product (%f22 : !axis.axis_factor<!axis.shape_axis<tensor<64xi8>, 0>, 64, 1>)
  %map = axis.map %lhs9, %lhs13, %lhs17, %lhs19 to %rhs10, %rhs14, %rhs18, %rhs20 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<64>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<64>]
  %in = tensor.empty() : tensor<64xi8>
  %h = distributed.Collective %in : tensor<64xi8> on %mesh_in : !axis.factor_group<8> to tensor<64xi8> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<64xi8>> -> tensor<64xi8>
}
// -----

// Frontier class: an extent-4 digit, where pairwise and Bruck all-to-all trade rounds for volume.
// CHECK: class=frontier plan=[[PLAN:[0-9]+]] memo=[[PLAN]] relative-error=0.000000
module @c3 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [3.000000e+11, 2.000000e+10], axis_latencies = [2.000000e-06, 1.000000e-05], launch_latency = 4.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<524288xi8> 0
  %to0 = axis.getaxis tensor<524288xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<524288xi8>, 0> <4, 131072>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<524288xi8>, 0>, 4, 131072>)
  %f9 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<524288xi8>, 0> <2, 65536>
  %lhs11 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rhs12 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<524288xi8>, 0>, 2, 65536>)
  %f13 = axis.factor %ti0 : !axis.shape_axis<tensor<524288xi8>, 0> <4, 131072>
  %f14 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %lhs15 = axis.product (%f13 : !axis.axis_factor<!axis.shape_axis<tensor<524288xi8>, 0>, 4, 131072>)
  %rhs16 = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>)
  %f17 = axis.factor %ti0 : !axis.shape_axis<tensor<524288xi8>, 0> <2, 65536>
  %f18 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs19 = axis.product (%f17 : !axis.axis_factor<!axis.shape_axis<tensor<524288xi8>, 0>, 2, 65536>)
  %rhs20 = axis.product (%f18 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f23 = axis.factor %ti0 : !axis.shape_axis<tensor<524288xi8>, 0> <65536, 1>
  %lhs21 = axis.product (%f23 : !axis.axis_factor<!axis.shape_axis<tensor<524288xi8>, 0>, 65536, 1>)
  %f24 = axis.factor %to0 : !axis.shape_axis<tensor<524288xi8>, 0> <65536, 1>
  %rhs22 = axis.product (%f24 : !axis.axis_factor<!axis.shape_axis<tensor<524288xi8>, 0>, 65536, 1>)
  %map = axis.map %lhs7, %lhs11, %lhs15, %lhs19, %lhs21 to %rhs8, %rhs12, %rhs16, %rhs20, %rhs22 : [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<65536>] [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<65536>]
  %in = tensor.empty() : tensor<524288xi8>
  %h = distributed.Collective %in : tensor<524288xi8> on %mesh_in : !axis.factor_group<8> to tensor<524288xi8> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<524288xi8>> -> tensor<524288xi8>
}
// -----

// Greedy class: several reduced digits.
// CHECK: class=greedy plan=[[PLAN:[0-9]+]] memo=[[PLAN]] relative-error=0.000000
module @c4 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [4.000000e+11, 1.000000e+10, 1.000000e+10], axis_latencies = [1.000000e-06, 5.000000e-06, 5.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<16384xi8> 0
  %to0 = axis.getaxis tensor<4096xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<16384xi8>, 0> <2, 8192>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %lhs9 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<16384xi8>, 0>, 2, 8192>)
  %rhs10 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f11 = axis.factor %ti0 : !axis.shape_axis<tensor<16384xi8>, 0> <2, 4096>
  %f12 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs13 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<16384xi8>, 0>, 2, 4096>)
  %rhs14 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f17 = axis.factor %ti0 : !axis.shape_axis<tensor<16384xi8>, 0> <4096, 1>
  %lhs15 = axis.product (%f17 : !axis.axis_factor<!axis.shape_axis<tensor<16384xi8>, 0>, 4096, 1>)
  %f18 = axis.factor %to0 : !axis.shape_axis<tensor<4096xi8>, 0> <4096, 1>
  %rhs16 = axis.product (%f18 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 4096, 1>)
  %rep21 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %f22 = axis.factor %rep21 : !distributed.replication_axis<4> <4, 1>
  %lhs19 = axis.product (%f22 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f23 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs20 = axis.product (%f23 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %map = axis.map %lhs9, %lhs13, %lhs15, %lhs19 to %rhs10, %rhs14, %rhs16, %rhs20 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4096>, !axis.factor_group<4>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4096>, !axis.factor_group<4>]
  %f24 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f25 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f26 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f24 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f25 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f26 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = tensor.empty() : tensor<16384xi8>
  %h = distributed.Collective %in : tensor<16384xi8> on %mesh_in : !axis.factor_group<16> to tensor<4096xi8> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%l: tensor<i8>, %r: tensor<i8>):
    %s = stablehlo.add %l, %r : tensor<i8>
    stablehlo.return %s : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4096xi8>> -> tensor<4096xi8>
}
// -----

// Greedy class: a free digit of extent 4 that a conjugation can swap onto.
// CHECK: class=greedy plan=[[PLAN:[0-9]+]] memo=[[PLAN]] relative-error=0.000000
module @c5 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [2.000000e+10, 3.000000e+11], axis_latencies = [5.000000e-06, 2.000000e-06], launch_latency = 4.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<1024xi8> 0
  %to0 = axis.getaxis tensor<4096xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<4096xi8>, 0> <4, 1024>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 4, 1024>)
  %f11 = axis.factor %ti0 : !axis.shape_axis<tensor<1024xi8>, 0> <1024, 1>
  %lhs9 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<1024xi8>, 0>, 1024, 1>)
  %f12 = axis.factor %to0 : !axis.shape_axis<tensor<4096xi8>, 0> <1024, 1>
  %rhs10 = axis.product (%f12 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 1024, 1>)
  %rep15 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %f16 = axis.factor %rep15 : !distributed.replication_axis<4> <4, 1>
  %lhs13 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f17 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs14 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f20 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %lhs18 = axis.product (%f20 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rep21 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %f22 = axis.factor %rep21 : !distributed.replication_axis<4> <4, 1>
  %rhs19 = axis.product (%f22 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %rep25 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %f26 = axis.factor %rep25 : !distributed.replication_axis<4> <4, 1>
  %lhs23 = axis.product (%f26 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f27 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %rhs24 = axis.product (%f27 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %map = axis.map %lhs7, %lhs9, %lhs13, %lhs18, %lhs23 to %rhs8, %rhs10, %rhs14, %rhs19, %rhs24 : [!axis.factor_group<4>, !axis.factor_group<1024>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<4>, !axis.factor_group<1024>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<4>]
  %in = tensor.empty() : tensor<1024xi8>
  %h = distributed.Collective %in : tensor<1024xi8> on %mesh_in : !axis.factor_group<16> to tensor<4096xi8> on %mesh_out : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4096xi8>> -> tensor<4096xi8>
}

