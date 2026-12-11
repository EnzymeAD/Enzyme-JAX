// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{rotate_spmd=1 multirotate_custom_call=1 wrap_custom_call=1 multipad_custom_call=1 multislice_custom_call=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Dynamic-shaped and out-of-bounds ops must fail pattern matching cleanly
// instead of asserting or emitting invalid stablehlo.slice IR.
sdy.mesh @mesh = <["y"=2]>
func.func @dynamic_and_oob_guards(
    %dyn: tensor<?xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
    %dyn_unsh: tensor<?xf32>,
    %stat: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<16xf32>, tensor<16xf32>) {
  %r_dyn = "enzymexla.rotate"(%dyn) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %r_dyn_unsh = "enzymexla.rotate"(%dyn_unsh) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %mr_dyn:3 = "enzymexla.multi_rotate"(%dyn) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>)
  %w_dyn = "enzymexla.wrap"(%dyn) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<?xf32>) -> tensor<?xf32>
  %r_oob_dim = "enzymexla.rotate"(%stat) <{amount = 1 : i32, dimension = 2 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %r_oob_amt = "enzymexla.rotate"(%stat) <{amount = 20 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  return %r_dyn, %r_dyn_unsh, %mr_dyn#0, %w_dyn, %r_oob_dim, %r_oob_amt : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @dynamic_and_oob_guards
// CHECK-NOT: _SPMDInternalOp_
// CHECK-NOT: stablehlo.slice
// CHECK: "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: "enzymexla.rotate"(%arg1) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}>
// CHECK: "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK: "enzymexla.rotate"(%arg2) <{amount = 1 : i32, dimension = 2 : i32}>
// CHECK: "enzymexla.rotate"(%arg2) <{amount = 20 : i32, dimension = 0 : i32}>

// -----

// Non-divisible sharded dimension (2 devices): tensor<9xf32> across 2 devices
// has shard_size=5 and last_shard_size=4. A left-rotate of 5 exceeds
// last_shard_size (4) so it must not lower to _SPMDInternalOp_MultiRotate with
// left_amount=5; instead it lowers to right_amount=4 (<= last_shard_size=4).
sdy.mesh @mesh = <["y"=2]>
func.func @non_divisible_last_shard_bound(%arg0: tensor<9xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) -> tensor<9xf32> {
  %r = "enzymexla.rotate"(%arg0) <{amount = 5 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<9xf32>) -> tensor<9xf32>
  return %r : tensor<9xf32>
}

// CHECK-LABEL: func.func @non_divisible_last_shard_bound
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=0,right_amount=4,bufferize=0"

// -----

// Non-divisible sharded dimension (3 devices): tensor<10xf32> across 3 devices
// has shard_size=4 and last_shard_size=2. Both left and right halo amounts must
// be <= last_shard_size (2) to avoid negative last-shard slice offsets in XLA's
// ConstructHaloExchangeSuperShard:
// - RotateOp(amount=7) has right_amount=3 in (last_shard_size=2, shard_size=4]:
//   must fall through to _SPMDInternalOp_RotateRight (not MultiRotate).
// - MultiRotateOp(left_amount=1, right_amount=3): must fall back to individual
//   rotates (with right-3 lowering to _SPMDInternalOp_RotateRight).
// - WrapOp(lhs=3, rhs=1): must fall back to slice+concat (not _SPMDInternalOp_Wrap).
sdy.mesh @mesh = <["y"=3]>
func.func @non_divisible_3dev_both_sides_bounds(
    %arg0: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<14xf32>) {
  %r = "enzymexla.rotate"(%arg0) <{amount = 7 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> tensor<10xf32>
  %mr:5 = "enzymexla.multi_rotate"(%arg0) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 3 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> (tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<10xf32>)
  %w = "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 3 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> tensor<14xf32>
  return %r, %mr#0, %mr#4, %w : tensor<10xf32>, tensor<10xf32>, tensor<10xf32>, tensor<14xf32>
}

// CHECK-LABEL: func.func @non_divisible_3dev_both_sides_bounds
// CHECK-NOT: right_amount=3
// CHECK-NOT: _SPMDInternalOp_Wrap
// CHECK-NOT: enzymexla.multi_rotate
// CHECK-NOT: enzymexla.rotate
// CHECK-NOT: enzymexla.wrap
// CHECK: stablehlo.custom_call @_SPMDInternalOp_RotateRight(%arg0) {backend_config = "dimension=0,amount=3"
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=1,right_amount=0,bufferize=0"
// CHECK: stablehlo.custom_call @_SPMDInternalOp_RotateRight(%arg0) {backend_config = "dimension=0,amount=3"
// CHECK: stablehlo.concatenate

// -----

// MultiPad shard-growth check must use participatingShards rather than
// numDevicesAlongDimension: for tensor<12xf32> across 5 devices, shardSize=3,
// participatingShards=4, and lastShardSize=3. Padding by amount=1 produces
// resultSize=13, where ceil(13/5)=3 == shardSize, but XLA's MultiPad checks
// ceil(13/participatingShards=4)=4 != 3 and would fail TF_RET_CHECK.
sdy.mesh @mesh = <["y"=5]>
func.func @multipad_participating_shards_growth_guard(
    %arg0: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<13xf32>, tensor<13xf32>) {
  %pad_val = stablehlo.constant dense<0.0> : tensor<f32>
  %mp:2 = "enzymexla.multi_pad"(%arg0, %pad_val) <{amount = 1 : i64, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<12xf32>, tensor<f32>) -> (tensor<13xf32>, tensor<13xf32>)
  return %mp#0, %mp#1 : tensor<13xf32>, tensor<13xf32>
}

// CHECK-LABEL: func.func @multipad_participating_shards_growth_guard
// CHECK-NOT: _SPMDInternalOp_MultiPad
// CHECK: "enzymexla.multi_pad"(%arg0
