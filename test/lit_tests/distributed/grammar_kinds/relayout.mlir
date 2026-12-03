// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=lower-collectives %s | FileCheck %s --check-prefix=LOWERED
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=check-parts %s -o /dev/null 2>&1 | count 0
// RUN: not enzymexlamlir-opt --verify-each --split-input-file "--distributed-lower-grammar-term=check-parts mutate=part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART
// RUN: not enzymexlamlir-opt --verify-each --split-input-file "--distributed-lower-grammar-term=check-parts mutate=drop-part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DROP
// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=mutate=lowering %s | FileCheck %s --check-prefix=MUTATED

// The base case of the relayout kind moves a tensor from its input layout to
// its output layout with one atomic distributed.Collective, which maps each
// logical dimension's input digits to its output digits. A mesh digit a side
// doesn't hold maps to or from a replication, and a digit held on neither side
// maps to a replication and back, so every mesh digit is covered on both sides.
//
// Each case is checked for:
// - the emitted collective, its types and the extents of its mapping pairs
//   (CHECK);
// - the lowered program, which with lower-collectives holds the StableHLO
//   primitives and no distributed or axis ops (LOWERED);
// - the parts the kind reports (PARTS);
// - the comparison of the parts with the lowering, which must be silent
//   (check-parts).
//
// mutate=part and mutate=drop-part make that comparison report a difference:
// PART expects the collective with its payload doubled plus one, against the
// real one, and DROP expects the missing part. mutate=lowering adds one to the
// lowered output (MUTATED). An identity relayout, which emits nothing, is in
// relayout_identity.mlir.

// Both mesh digits move from dimension 0 to dimension 1: all-to-alls, one per
// digit, each from tile to tile.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 65
// PART: against
// PART: payload bytes: 32
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<4x2xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<1x8xf32> on {{.*}} to tensor<4x2xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<4x2xf32>
// LOWERED: "stablehlo.all_to_all"({{.*}}replica_groups = dense<{{\[\[0, 2\], \[1, 3\]\]}}>
// LOWERED: "stablehlo.all_to_all"({{.*}}replica_groups = dense<{{\[\[0, 1\], \[2, 3\]\]}}>
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in tile(out0.0) out tile(in1.0) => tile-to-tile
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in tile(out0.1) out tile(in1.1) => tile-to-tile
// PARTS: payload bytes: 32
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<4x2xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<4x2xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @all_to_all(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 4>, array<i64: 2, 2, 2>], layout = [array<i64: 1, 0>, array<i64: 1, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A mesh digit the output doesn't hold is gathered: it maps to a replication.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 65
// PART: against
// PART: payload bytes: 32
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<2x8xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8>, !axis.factor_group<2>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<1x8xf32> on {{.*}} to tensor<2x8xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<2x8xf32>
// LOWERED: "stablehlo.all_gather"(%[[ARG]])
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => no-op
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in tile(out0.0) out replicate => all-gather
// PARTS: payload bytes: 32
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<2x8xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<2x8xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @all_gather(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A mesh digit only the output holds is sliced locally: a replication maps to it.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 129
// PART: against
// PART: payload bytes: 64
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x8xf32>) -> tensor<1x8xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8>, !axis.factor_group<2>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<2x8xf32> on {{.*}} to tensor<1x8xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<2x8xf32>) -> tensor<1x8xf32>
// LOWERED: stablehlo.dynamic_slice %[[ARG]]
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => no-op
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in replicate out tile(in0.0) => local-slice
// PARTS: payload bytes: 64
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<2x8xf32>) -> tensor<1x8xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1x8xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @local_slice(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Two mesh digits trade places on the tensor: a permutation between devices.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 65
// PART: against
// PART: payload bytes: 32
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<1x8xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<1x8xf32> on {{.*}} to tensor<1x8xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<1x8xf32>
// LOWERED: "stablehlo.collective_permute"(%[[ARG]])
// LOWERED: source_target_pairs = dense<{{\[\[0, 0\], \[1, 2\], \[2, 1\], \[3, 3\]\]}}>
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in mesh(mesh1.0) out mesh(mesh1.0) => permute
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => permute
// PARTS: payload bytes: 32
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<1x8xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1x8xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @swap_mesh_digits(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 1>, array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A local dimension of 4 is re-cut as two mesh digits of 2: two local slices.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 257
// PART: against
// PART: payload bytes: 128
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<4x8xf32>) -> tensor<1x8xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<4x8xf32> on {{.*}} to tensor<1x8xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<4x8xf32>) -> tensor<1x8xf32>
// LOWERED: stablehlo.dynamic_slice {{.*}} sizes = [1, 1, 8]
// LOWERED-NOT: stablehlo.dynamic_slice
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in replicate out tile(in0.0) => local-slice
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in replicate out tile(in0.1) => local-slice
// PARTS: payload bytes: 128
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<4x8xf32>) -> tensor<1x8xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1x8xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @refactor_local_to_mesh(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 4>, array<i64: 8>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The output's local digits merge into one dimension, minor digit first: only a local transpose, no mesh communication.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 65
// PART: against
// PART: payload bytes: 32
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x4xf32>) -> tensor<8xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<2x4xf32> on {{.*}} to tensor<8xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<2x4xf32>) -> tensor<8xf32>
// LOWERED: stablehlo.transpose %[[ARG]], dims = [1, 0]
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => no-op
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in mesh(mesh1.0) out mesh(mesh1.0) => no-op
// PARTS: payload bytes: 32
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<2x4xf32>) -> tensor<8xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<8xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @local_order(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>], local = [array<i64: 1, 1, 0, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A local dimension of 6 is cut 2*3 on the input and 3*2 on the output, beside a held digit: the same row-major layout, so nothing moves.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 49
// PART: against
// PART: payload bytes: 24
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x6xf32>) -> tensor<1x6xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<6>, !axis.factor_group<2>, !axis.factor_group<2>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<1x6xf32> on {{.*}} to tensor<1x6xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<1x6xf32>) -> tensor<1x6xf32>
// LOWERED: return %[[ARG]]
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => no-op
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in replicate out replicate => no-op
// PARTS: payload bytes: 24
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<1x6xf32>) -> tensor<1x6xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1x6xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @unaligned_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<2><2, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %a1 = distributed.LogicalMeshAxes 6 : !distributed.logical_mesh_axis<6>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<6><6, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>)
  %b0 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<2><2, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %b1 = distributed.LogicalMeshAxes 6 : !distributed.logical_mesh_axis<6>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<6><6, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<2>, %p1 : !axis.factor_group<6>, %q0 : !axis.factor_group<2>, %q1 : !axis.factor_group<6>) roles <([i, j])->([k, l]) {i=2, j=6, k=2, l=6}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2, 3>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 3, 2>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A mesh digit of 2 is the major 2 of a 2*3 cut on the input and the minor 2 of a 3*2 cut on the output: an indivisible piece mixing the digit with the local 3.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 25
// PART: against
// PART: payload bytes: 12
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x3xf32>) -> tensor<1x3xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<6>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<1x3xf32> on {{.*}} to tensor<1x3xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<1x3xf32>) -> tensor<1x3xf32>
// LOWERED: "stablehlo.all_gather"(%[[ARG]])
// LOWERED: stablehlo.dynamic_slice
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => no-op
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in piece(0)[0] out piece(0)[1] => piece
// PARTS: piece0: extent 6 lhs mesh1.0, in1.0 rhs out1.0, mesh1.0
// PARTS: payload bytes: 12
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<1x3xf32>) -> tensor<1x3xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1x3xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @unaligned_with_mesh(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<2><2, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %a1 = distributed.LogicalMeshAxes 6 : !distributed.logical_mesh_axis<6>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<6><6, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>)
  %b0 = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<2><2, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %b1 = distributed.LogicalMeshAxes 6 : !distributed.logical_mesh_axis<6>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<6><6, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<2>, %p1 : !axis.factor_group<6>, %q0 : !axis.factor_group<2>, %q1 : !axis.factor_group<6>) roles <([i, j])->([k, l]) {i=2, j=6, k=2, l=6}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2, 3>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 3, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 1>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<6>, 6, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Three digits over a 4-way and a 2-way physical axis move from dimension 0 to dimension 1. The two digits of the 4-way axis are one all-to-all over its four devices.
// PART: error: part 0 differs from the lowering: collective
// PART: payload bytes: 65
// PART: against
// PART: payload bytes: 32
// DROP: error: parts has 0 entries, but lowering emits 1
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<8x1xf32>
// CHECK: axis.map {{.*}} : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
// CHECK: %[[COLLECTIVE:.*]] = distributed.Collective %[[ARG]] : tensor<1x8xf32> on {{.*}} to tensor<8x1xf32> on {{.*}} reduces () maps
// CHECK-NEXT: %[[RESULT:.*]] = distributed.Await %[[COLLECTIVE]]
// CHECK-NEXT: return %[[RESULT]]
// LOWERED-LABEL: func.func private @main_per_device(
// LOWERED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<8x1xf32>
// LOWERED: "stablehlo.all_to_all"({{.*}}replica_groups = dense<{{\[\[0, 1\], \[2, 3\], \[4, 5\], \[6, 7\]\]}}>
// LOWERED: "stablehlo.all_to_all"({{.*}}replica_groups = dense<{{\[\[0, 2, 4, 6\], \[1, 3, 5, 7\]\]}}>{{.*}}split_count = 4
// LOWERED-NOT: {{distributed\.[A-Z]}}
// LOWERED-NOT: {{axis\.}}
// PARTS: part collective, element bytes 4
// PARTS-NEXT: mesh0.0: extent 2 stride 2 in tile(out0.0) out tile(in1.0) => tile-to-tile
// PARTS-NEXT: mesh0.1: extent 2 stride 1 in tile(out0.1) out tile(in1.1) => tile-to-tile
// PARTS-NEXT: mesh1.0: extent 2 stride 1 in tile(out0.2) out tile(in1.2) => tile-to-tile
// PARTS: payload bytes: 32
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<1x8xf32>) -> tensor<8x1xf32>
// MUTATED: %[[AWAITED:.*]] = distributed.Await
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<8x1xf32>
// MUTATED-NEXT: stablehlo.add %[[AWAITED]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @all_to_all_two_axis_mesh(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<8><8, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<8><8, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<8>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<8>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=8, j=8, k=8, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 0, 1>, array<i64: 0, 2>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2, 2, 2>], layout = [array<i64: 1, 0>, array<i64: 1, 1>, array<i64: 1, 2>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
