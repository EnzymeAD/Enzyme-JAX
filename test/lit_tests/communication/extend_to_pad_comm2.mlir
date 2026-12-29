// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{extend_to_pad_comm2=1 extend_comm=0 extend_to_pad_comm=0 extend_dus_like=0})" --split-input-file %s | FileCheck %s

// Divisible 3D extend with both lhs and rhs lowers to a single pad plus a
// zero-communication local edge fill in sdy.manual_computation.
sdy.mesh @mesh = <["x"=2, "y"=2]>
// CHECK-LABEL: func.func @extend_local_both_sides
func.func @extend_local_both_sides(
    %arg0: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x114x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) {
  // CHECK: %[[PAD:.*]] = stablehlo.pad %arg0, %{{.*}}, low = [0, 1, 0], high = [0, 1, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>, tensor<f32>) -> tensor<4x114x112xf32>
  // CHECK-NOT: stablehlo.pad
  // CHECK: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<114xi32>
  // CHECK: %[[MC:.*]] = sdy.manual_computation(%[[PAD]], %[[IOTA]]) in_shardings=[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{"y"}]>] out_shardings=[<@mesh, [{}, {"y"}, {"x"}]>] manual_axes={"x", "y"} (%[[A:.*]]: tensor<4x57x56xf32>, %[[I:.*]]: tensor<57xi32>) {
  // CHECK-DAG: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-DAG: %[[CLAST:.*]] = stablehlo.constant dense<57> : tensor<i32>
  // CHECK:   %[[S0:.*]] = stablehlo.slice %[[I]] [0:1] : (tensor<57xi32>) -> tensor<1xi32>
  // CHECK:   %[[IDX:.*]] = stablehlo.reshape %[[S0]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK:   %[[IS0:.*]] = stablehlo.compare  EQ, %[[IDX]], %[[C0]]
  // CHECK:   %[[LSRC:.*]] = stablehlo.slice %[[A]] [0:4, 1:2, 0:56] : (tensor<4x57x56xf32>) -> tensor<4x1x56xf32>
  // CHECK:   %[[LREST:.*]] = stablehlo.slice %[[A]] [0:4, 1:57, 0:56] : (tensor<4x57x56xf32>) -> tensor<4x56x56xf32>
  // CHECK:   %[[LCAT:.*]] = stablehlo.concatenate %[[LSRC]], %[[LREST]], dim = 1
  // CHECK:   %[[AFTERL:.*]] = stablehlo.select %[[IS0]], %[[LCAT]], %[[A]]
  // CHECK:   %[[ISLAST:.*]] = stablehlo.compare  EQ, %[[IDX]], %[[CLAST]]
  // CHECK:   %[[RKEEP:.*]] = stablehlo.slice %[[AFTERL]] [0:4, 0:56, 0:56] : (tensor<4x57x56xf32>) -> tensor<4x56x56xf32>
  // CHECK:   %[[RSRC:.*]] = stablehlo.slice %[[AFTERL]] [0:4, 55:56, 0:56] : (tensor<4x57x56xf32>) -> tensor<4x1x56xf32>
  // CHECK:   %[[RCAT:.*]] = stablehlo.concatenate %[[RKEEP]], %[[RSRC]], dim = 1
  // CHECK:   %[[RES:.*]] = stablehlo.select %[[ISLAST]], %[[RCAT]], %[[AFTERL]]
  // CHECK:   sdy.return %[[RES]] : tensor<4x57x56xf32>
  // CHECK: } : (tensor<4x114x112xf32>, tensor<114xi32>) -> tensor<4x114x112xf32>
  // CHECK-NEXT: return %[[MC]]
  %0 = "enzymexla.extend"(%arg0) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 1 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<4x112x112xf32>) -> tensor<4x114x112xf32>
  return %0 : tensor<4x114x112xf32>
}

// -----

// Left-only extend with lhs=2 emits only the first-shard select.
sdy.mesh @mesh = <["x"=2, "y"=2]>
// CHECK-LABEL: func.func @extend_local_lhs_only
func.func @extend_local_lhs_only(
    %arg0: tensor<4x10x12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x12x12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) {
  // CHECK: stablehlo.pad %arg0, %{{.*}}, low = [0, 2, 0], high = [0, 0, 0], interior = [0, 0, 0]
  // CHECK-NOT: stablehlo.pad
  // CHECK: sdy.manual_computation
  // CHECK:   stablehlo.constant dense<0> : tensor<i32>
  // CHECK:   stablehlo.slice %{{.*}} [0:4, 2:4, 0:6] : (tensor<4x6x6xf32>) -> tensor<4x2x6xf32>
  // CHECK:   stablehlo.slice %{{.*}} [0:4, 2:6, 0:6] : (tensor<4x6x6xf32>) -> tensor<4x4x6xf32>
  // CHECK:   stablehlo.select
  // CHECK-NOT: stablehlo.select
  // CHECK:   sdy.return
  %0 = "enzymexla.extend"(%arg0) <{dimension = 1 : i64, lhs = 2 : i64, rhs = 0 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<4x10x12xf32>) -> tensor<4x12x12xf32>
  return %0 : tensor<4x12x12xf32>
}

// -----

// Right-only extend with rhs=2 emits only the last-shard select.
sdy.mesh @mesh = <["x"=2, "y"=2]>
// CHECK-LABEL: func.func @extend_local_rhs_only
func.func @extend_local_rhs_only(
    %arg0: tensor<4x10x12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x12x12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) {
  // CHECK: stablehlo.pad %arg0, %{{.*}}, low = [0, 0, 0], high = [0, 2, 0], interior = [0, 0, 0]
  // CHECK-NOT: stablehlo.pad
  // CHECK: sdy.manual_computation
  // CHECK:   stablehlo.constant dense<6> : tensor<i32>
  // CHECK:   stablehlo.slice %{{.*}} [0:4, 0:4, 0:6] : (tensor<4x6x6xf32>) -> tensor<4x4x6xf32>
  // CHECK:   stablehlo.slice %{{.*}} [0:4, 2:4, 0:6] : (tensor<4x6x6xf32>) -> tensor<4x2x6xf32>
  // CHECK:   stablehlo.select
  // CHECK-NOT: stablehlo.select
  // CHECK:   sdy.return
  %0 = "enzymexla.extend"(%arg0) <{dimension = 1 : i64, lhs = 0 : i64, rhs = 2 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<4x10x12xf32>) -> tensor<4x12x12xf32>
  return %0 : tensor<4x12x12xf32>
}

// -----

// Non-divisible output along extendDim (113 on 2 devices, lhs=1, rhs=0) pads
// to 114 (exact shard size 57), fills locally, and slices back to 113.
sdy.mesh @mesh = <["x"=2, "y"=2]>
// CHECK-LABEL: func.func @extend_local_nondivisible_lhs
func.func @extend_local_nondivisible_lhs(
    %arg0: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x113x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) {
  // CHECK: %[[PAD:.*]] = stablehlo.pad %arg0, %{{.*}}, low = [0, 1, 0], high = [0, 1, 0], interior = [0, 0, 0] {{.*}} -> tensor<4x114x112xf32>
  // CHECK-NOT: stablehlo.pad
  // CHECK: %[[MC:.*]] = sdy.manual_computation(%[[PAD]], %{{.*}})
  // CHECK:   sdy.return %{{.*}} : tensor<4x57x56xf32>
  // CHECK: } : (tensor<4x114x112xf32>, tensor<114xi32>) -> tensor<4x114x112xf32>
  // CHECK: %[[OUT:.*]] = stablehlo.slice %[[MC]] [0:4, 0:113, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x114x112xf32>) -> tensor<4x113x112xf32>
  // CHECK-NEXT: return %[[OUT]]
  %0 = "enzymexla.extend"(%arg0) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 0 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<4x112x112xf32>) -> tensor<4x113x112xf32>
  return %0 : tensor<4x113x112xf32>
}

// -----

// Non-divisible output along extendDim with rhs=1 preserves the trailing pad
// element inside manual_computation and slices back to 113.
sdy.mesh @mesh = <["x"=2, "y"=2]>
// CHECK-LABEL: func.func @extend_local_nondivisible_rhs
func.func @extend_local_nondivisible_rhs(
    %arg0: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x113x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) {
  // CHECK: %[[PAD:.*]] = stablehlo.pad %arg0, %{{.*}}, low = [0, 0, 0], high = [0, 2, 0], interior = [0, 0, 0] {{.*}} -> tensor<4x114x112xf32>
  // CHECK-NOT: stablehlo.pad
  // CHECK: %[[MC:.*]] = sdy.manual_computation(%[[PAD]], %{{.*}})
  // CHECK:   stablehlo.constant dense<57> : tensor<i32>
  // CHECK:   %[[RKEEP:.*]] = stablehlo.slice %{{.*}} [0:4, 0:55, 0:56] : (tensor<4x57x56xf32>) -> tensor<4x55x56xf32>
  // CHECK:   %[[RSRC:.*]] = stablehlo.slice %{{.*}} [0:4, 54:55, 0:56] : (tensor<4x57x56xf32>) -> tensor<4x1x56xf32>
  // CHECK:   %[[RPAD:.*]] = stablehlo.slice %{{.*}} [0:4, 56:57, 0:56] : (tensor<4x57x56xf32>) -> tensor<4x1x56xf32>
  // CHECK:   stablehlo.concatenate %[[RKEEP]], %[[RSRC]], %[[RPAD]], dim = 1
  // CHECK:   sdy.return
  // CHECK: } : (tensor<4x114x112xf32>, tensor<114xi32>) -> tensor<4x114x112xf32>
  // CHECK: %[[OUT:.*]] = stablehlo.slice %[[MC]] [0:4, 0:113, 0:112]
  // CHECK-NEXT: return %[[OUT]]
  %0 = "enzymexla.extend"(%arg0) <{dimension = 1 : i64, lhs = 0 : i64, rhs = 1 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<4x112x112xf32>) -> tensor<4x113x112xf32>
  return %0 : tensor<4x113x112xf32>
}

// -----

// Non-divisible orthogonal sharded dimension is padded alongside extendDim and
// sliced back after manual_computation.
sdy.mesh @mesh = <["x"=2, "y"=2]>
// CHECK-LABEL: func.func @extend_local_nondivisible_orthogonal
func.func @extend_local_nondivisible_orthogonal(
    %arg0: tensor<4x111x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x111x114xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) {
  // CHECK: sdy.manual_computation({{.*}}) {{.*}} (%{{.*}}: tensor<4x56x57xf32>, %{{.*}}: tensor<57xi32>)
  // CHECK: %[[OUT:.*]] = stablehlo.slice %{{.*}} [0:4, 0:111, 0:114] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x114xf32>) -> tensor<4x111x114xf32>
  // CHECK-NEXT: return %[[OUT]]
  %0 = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<4x111x112xf32>) -> tensor<4x111x114xf32>
  return %0 : tensor<4x111x114xf32>
}

// -----

// Participating shard count < device count (outSize=6 on 4 devices -> shardSize=2,
// participatingShards=3, lastStart=4, lastShardSize=2): targets shard 2 (startIdx=4).
sdy.mesh @mesh4 = <["x"=4]>
// CHECK-LABEL: func.func @extend_local_fewer_participating_shards
func.func @extend_local_fewer_participating_shards(
    %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh4, [{"x"}]>})
    -> (tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh4, [{"x"}]>}) {
  // CHECK: stablehlo.pad %arg0, %{{.*}}, low = [1], high = [3], interior = [0] {{.*}} -> tensor<8xf32>
  // CHECK: sdy.manual_computation
  // CHECK-DAG: stablehlo.constant dense<0> : tensor<i32>
  // CHECK-DAG: stablehlo.constant dense<4> : tensor<i32>
  // CHECK:   sdy.return %{{.*}} : tensor<2xf32>
  // CHECK: } : (tensor<8xf32>, tensor<8xi32>) -> tensor<8xf32>
  // CHECK: %[[OUT:.*]] = stablehlo.slice %{{.*}} [0:6]
  // CHECK-NEXT: return %[[OUT]]
  %0 = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh4, [{"x"}]>]>}
       : (tensor<4xf32>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}

// -----

// Fallback when 2 * lhs > localOutSize (outSize=9 on 2 devices -> localOutSize=5 < 6).
sdy.mesh @mesh2 = <["x"=2]>
// CHECK-LABEL: func.func @fallback_lhs_exceeds_half_shard
func.func @fallback_lhs_exceeds_half_shard(
    %arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"x"}]>})
    -> (tensor<9xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"x"}]>}) {
  // CHECK-NOT: sdy.manual_computation
  // CHECK: stablehlo.pad %arg0, %{{.*}}, low = [3], high = [0]
  // CHECK: stablehlo.pad %arg0, %{{.*}}, low = [0], high = [3]
  // CHECK: stablehlo.select
  %0 = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 3 : i64, rhs = 0 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"x"}]>]>}
       : (tensor<6xf32>) -> tensor<9xf32>
  return %0 : tensor<9xf32>
}

// -----

// Fallback when 2 * rhs > lastShardSize (outSize=8 on 3 devices -> shardSize=3,
// lastShardSize=2 < 2*rhs=4).
sdy.mesh @mesh3 = <["x"=3]>
// CHECK-LABEL: func.func @fallback_rhs_exceeds_half_last_shard
func.func @fallback_rhs_exceeds_half_last_shard(
    %arg0: tensor<5xf32> {sdy.sharding = #sdy.sharding<@mesh3, [{"x"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh3, [{"x"}]>}) {
  // CHECK-NOT: sdy.manual_computation
  // CHECK: stablehlo.pad %arg0, %{{.*}}, low = [1], high = [2]
  // CHECK: stablehlo.select
  %0 = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 2 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh3, [{"x"}]>]>}
       : (tensor<5xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Fallback on sub-axis sharding.
sdy.mesh @mesh4 = <["x"=4]>
// CHECK-LABEL: func.func @fallback_sub_axis
func.func @fallback_sub_axis(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh4, [{"x":(1)2}]>})
    -> (tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh4, [{"x":(1)2}]>}) {
  // CHECK-NOT: sdy.manual_computation
  // CHECK: stablehlo.pad
  // CHECK: stablehlo.select
  %0 = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh4, [{"x":(1)2}]>]>}
       : (tensor<8xf32>) -> tensor<10xf32>
  return %0 : tensor<10xf32>
}

// -----

// Fallback when unreduced axes are present.
sdy.mesh @mesh22 = <["x"=2, "y"=2]>
// CHECK-LABEL: func.func @fallback_unreduced_axes
func.func @fallback_unreduced_axes(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh22, [{"x"}], unreduced={"y"}>})
    -> (tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh22, [{"x"}], unreduced={"y"}>}) {
  // CHECK-NOT: sdy.manual_computation
  // CHECK: stablehlo.pad
  // CHECK: stablehlo.select
  %0 = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh22, [{"x"}], unreduced={"y"}>]>}
       : (tensor<8xf32>) -> tensor<10xf32>
  return %0 : tensor<10xf32>
}

// -----

// Fallback when lhs exceeds the operand size along extendDim.
sdy.mesh @mesh2 = <["x"=2]>
// CHECK-LABEL: func.func @fallback_lhs_exceeds_input_size
func.func @fallback_lhs_exceeds_input_size(
    %arg0: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"x"}]>})
    -> (tensor<5xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"x"}]>}) {
  // CHECK-NOT: sdy.manual_computation
  // CHECK: stablehlo.pad
  // CHECK: stablehlo.select
  %0 = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 3 : i64, rhs = 0 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"x"}]>]>}
       : (tensor<2xf32>) -> tensor<5xf32>
  return %0 : tensor<5xf32>
}
