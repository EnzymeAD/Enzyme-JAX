// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="flat-plan=6:-,-,-,-" --distributed-search-lowering-pipeline %s | FileCheck %s --check-prefix=DECLINE --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="flat-plan=2:2,3,4,5;6:-,-,-,-" --distributed-search-lowering-pipeline %s | FileCheck %s --check-prefix=GATHER --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: enzymexlamlir-opt --distributed-manifest-units="flat-plan=2:2,3,4,5;6:-,-,-,-" --distributed-search-lowering-pipeline --distributed-print-hlo-collectives=check-summaries %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SUMMARIES --implicit-check-not=error

// Given flat plans lowered per device by the search's lowering pipeline, whose
// own manifest pass then finds no unit: a 64-point fft on the 16-device mesh
// (axes of extent 4, so 4 two-way mask digits) with its input local, which
// every mask digit replicates, and its output held by both mesh axes.

// Decline: one run at the all-replicated layout, which the local input already
// is, so there is no enter edge. The fft runs over the full 64 points and the
// leave edge slices the replicated result.
// DECLINE-LABEL: func.func @fft64_held_output_4x4
// DECLINE-NOT: stablehlo.{{(dynamic_slice|all_gather|all_to_all|collective_permute)}}
// DECLINE: stablehlo.fft %{{.*}}, type = FFT, length = [64] {{.*}} : (tensor<64xcomplex<f32>>)
// DECLINE: stablehlo.dynamic_slice
// DECLINE-NOT: stablehlo.{{(all_gather|all_to_all|collective_permute)}}
// DECLINE: return

// The enter edge slices the local input to the first run's held layout, the
// change gathers to the all-replicated layout, and the leave edge slices the
// result to the output's layout.
// GATHER-LABEL: func.func @fft64_held_output_4x4
// GATHER: stablehlo.dynamic_slice
// GATHER: stablehlo.fft %{{.*}}, type = FFT, length = [4]
// GATHER: stablehlo.all_gather
// GATHER: stablehlo.fft %{{.*}}, type = FFT, length = [16]
// GATHER: stablehlo.dynamic_slice
// GATHER: return

// The same lowering read back by the exported-program decoder: each lowered
// collective of the gathering plan decodes to one step of its own kind on
// one physical axis, the step its plan emitted.
// SUMMARIES: remark: check-summaries: 0 permutes agree with their summaries, 2 collectives decode to one step of their kind

!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh16 device_target "cpu" axes [!p0, !p1]
func.func @fft64_held_output_4x4(%g: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh16 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 64 : <64>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<64><64, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<64>, 64, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p0, 4, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!p1, 4, 1>)
  %out = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>, %f2 : !axis.axis_factor<!p0, 4, 1>, %f3 : !axis.axis_factor<!p1, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<64>) : tensor<64xcomplex<f32>> -> tensor<1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<64>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 3]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  %r = distributed.CastLocalToGlobal %y axes (%out : !axis.factor_group<64>) : tensor<1xcomplex<f32>> -> tensor<64xcomplex<f32>>
  return %r : tensor<64xcomplex<f32>>
}
