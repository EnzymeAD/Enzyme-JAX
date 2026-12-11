// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=slice_rotate},transform-interpreter,enzyme-hlo-remove-transform,optimize-communication{rotate_spmd=1 multirotate_custom_call=1 wrap_custom_call=1 multipad_custom_call=1 multislice_custom_call=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// SliceRotate must preserve sdy.sharding on both the hoisted RotateOp and the
// resulting SliceOps so downstream RotateSpmdOptimize lowers the hoisted rotate
// cleanly without leaving unsharded ops that crash XLA SPMD halo exchange.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @slice_rotate_preserves_sharding(%arg0: tensor<8x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> (tensor<2x16x32xf32>, tensor<3x16x32xf32>) {
  %s0 = stablehlo.slice %arg0 [0:2, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<2x16x32xf32>
  %s1 = stablehlo.slice %arg0 [3:6, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<3x16x32xf32>
  %r0 = "enzymexla.rotate"(%s0) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<2x16x32xf32>) -> tensor<2x16x32xf32>
  %r1 = "enzymexla.rotate"(%s1) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<3x16x32xf32>) -> tensor<3x16x32xf32>
  return %r0, %r1 : tensor<2x16x32xf32>, tensor<3x16x32xf32>
}

// CHECK-LABEL: func.func @slice_rotate_preserves_sharding
// CHECK: %[[MR:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [0:2, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [3:6, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}

// -----

// SliceRotate's BlockArgument fallback: inside a stablehlo.while body, the
// loop-carried block argument has no direct sdy.sharding attribute; SliceRotate
// propagates the common sharding of the candidate RotateOps onto the hoisted
// RotateOp, and RotateSpmdOptimize resolves the while block argument's sharding
// from its sharded init operand.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @slice_rotate_while_block_arg_fallback(%arg0: tensor<8x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> tensor<8x16x32xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %res:2 = stablehlo.while(%iter0 = %c0, %iter1 = %arg0) : tensor<i32>, tensor<8x16x32xf32>
    cond {
      %cond = stablehlo.compare LT, %iter0, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next0 = stablehlo.add %iter0, %c1 : tensor<i32>
      %s0 = stablehlo.slice %iter1 [0:4, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<4x16x32xf32>
      %s1 = stablehlo.slice %iter1 [4:8, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<8x16x32xf32>) -> tensor<4x16x32xf32>
      %r0 = "enzymexla.rotate"(%s0) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>) -> tensor<4x16x32xf32>
      %r1 = "enzymexla.rotate"(%s1) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>) -> tensor<4x16x32xf32>
      %next1 = stablehlo.concatenate %r0, %r1, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>, tensor<4x16x32xf32>) -> tensor<8x16x32xf32>
      stablehlo.return %next0, %next1 : tensor<i32>, tensor<8x16x32xf32>
    }
  return %res#1 : tensor<8x16x32xf32>
}

// CHECK-LABEL: func.func @slice_rotate_while_block_arg_fallback
// CHECK: stablehlo.while(%{{.+}} = %{{.+}}, %[[IT:.+]] = %arg0)
// CHECK: do {
// CHECK: %[[MR:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[IT]]) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [0:4, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-DAG: stablehlo.slice %[[MR]]#0 [4:8, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}

// -----

// Do not emit _SPMDInternalOp_MultiRotate or _SPMDInternalOp_Wrap when the
// operand is an unsharded op, an unannotated function argument, or replicated
// along the halo exchange dimension: XLA SPMD's ConstructHaloExchangeSuperShard
// requires an explicitly sharded operand.
sdy.mesh @mesh = <["y"=2]>
func.func @skip_unsharded_or_replicated_spmd_operands(
    %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %unannotated: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<18xf32>) {
  %unsharded = stablehlo.negate %arg0 : tensor<16xf32>
  %r0 = "enzymexla.rotate"(%unsharded) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %r1 = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %r2 = "enzymexla.rotate"(%unannotated) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %w = "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<18xf32>
  return %r0, %r1, %r2, %w : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<18xf32>
}

// CHECK-LABEL: func.func @skip_unsharded_or_replicated_spmd_operands
// CHECK-NOT: _SPMDInternalOp_MultiRotate
// CHECK-NOT: _SPMDInternalOp_RotateRight
// CHECK-NOT: _SPMDInternalOp_Wrap
// CHECK-NOT: enzymexla.rotate
// CHECK-NOT: enzymexla.wrap
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.concatenate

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

// Do not emit _SPMDInternalOp_MultiRotate on a compile-time constant expression
// (e.g. reshape(broadcast(transpose(constant)))), which XLA's constant folding
// collapses into an unsharded broadcast before TpuSpmdPartitioner. Lower it to
// StableHLO slice+concat so no enzymexla.rotate escapes the final pass.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @skip_constant_broadcast_rotate() -> tensor<2x8x4xi1> {
  %cst = stablehlo.constant dense<[[true, false], [false, true], [true, true], [false, false]]> : tensor<4x2xi1>
  %tr = stablehlo.transpose %cst, dims = [1, 0] : (tensor<4x2xi1>) -> tensor<2x4xi1>
  %bc = stablehlo.broadcast_in_dim %tr, dims = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {}, {"x"}]>]>} : (tensor<2x4xi1>) -> tensor<2x2x4x4xi1>
  %rs = stablehlo.reshape %bc {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<2x2x4x4xi1>) -> tensor<2x8x4xi1>
  %r = "enzymexla.rotate"(%rs) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<2x8x4xi1>) -> tensor<2x8x4xi1>
  return %r : tensor<2x8x4xi1>
}

// CHECK-LABEL: func.func @skip_constant_broadcast_rotate
// CHECK-NOT: _SPMDInternalOp_MultiRotate
// CHECK-NOT: enzymexla.rotate
// CHECK: stablehlo.concatenate

// -----

// stablehlo.while block-argument sharding & constant-tree resolution:
// - %iter_unsharded (unsharded init, no while result sharding) -> rejected
// - %iter_inv_cst (loop-invariant sharded constant init) -> rejected
// - %iter_dyn_cst (sharded constant init, runtime-mutated in body) -> allowed
sdy.mesh @mesh = <["y"=2]>
func.func @while_block_arg_sharding_and_constant_guards(
    %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %unsharded = stablehlo.negate %arg0 : tensor<16xf32>
  %cst_inv = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<1.0> : tensor<16xf32>
  %cst_dyn = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<0.0> : tensor<16xf32>
  %res:4 = stablehlo.while(
      %i = %c0,
      %iter_unsharded = %unsharded,
      %iter_inv_cst = %cst_inv,
      %iter_dyn_cst = %cst_dyn) : tensor<i32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
    cond {
      %cond = stablehlo.compare LT, %i, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %r_unsh = "enzymexla.rotate"(%iter_unsharded) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
      %r_inv = "enzymexla.rotate"(%iter_inv_cst) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
      %r_dyn = "enzymexla.rotate"(%iter_dyn_cst) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
      %ndyn = stablehlo.add %r_dyn, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<16xf32>
      %ninv_use = stablehlo.add %r_unsh, %r_inv {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<16xf32>
      stablehlo.return %ni, %ninv_use, %iter_inv_cst, %ndyn : tensor<i32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
    }
  return %res#1, %res#2, %res#3 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @while_block_arg_sharding_and_constant_guards
// CHECK: stablehlo.while(%{{.+}} = %{{.+}}, %[[UNSH:.+]] = %{{.+}}, %[[INV:.+]] = %{{.+}}, %[[DYN:.+]] = %{{.+}})
// CHECK: do {
// CHECK-NOT: _SPMDInternalOp_MultiRotate(%[[UNSH]])
// CHECK-NOT: _SPMDInternalOp_MultiRotate(%[[INV]])
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[DYN]]) {backend_config = "dimension=0,left_amount=1,right_amount=0,bufferize=0"
// CHECK-NOT: enzymexla.rotate

// -----

// MultiPad and MultiSlice guards: reject unsharded, replicated, constant-tree,
// and out-of-last-shard-bound operands; allow sharded while block arguments.
sdy.mesh @mesh = <["y"=3]>
func.func @multipad_and_multislice_guards(
    %replicated: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %sharded: tensor<10xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<11xf32>, tensor<11xf32>, tensor<13xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) {
  %pad_val = stablehlo.constant dense<0.0> : tensor<f32>
  %cst_tree = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<1.0> : tensor<10xf32>
  // Replicated MultiPad -> must not lower to _SPMDInternalOp_MultiPad.
  %mp_rep:2 = "enzymexla.multi_pad"(%replicated, %pad_val) <{amount = 1 : i64, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>, tensor<f32>) -> (tensor<11xf32>, tensor<11xf32>)
  // Constant-tree MultiPad -> must not lower to _SPMDInternalOp_MultiPad.
  %mp_cst:2 = "enzymexla.multi_pad"(%cst_tree, %pad_val) <{amount = 1 : i64, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>, tensor<f32>) -> (tensor<11xf32>, tensor<11xf32>)
  // Non-divisible 3-device MultiPad with amount=3 > last_shard_size=2 -> must not lower.
  %mp_oob:4 = "enzymexla.multi_pad"(%sharded, %pad_val) <{amount = 3 : i64, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>, tensor<f32>) -> (tensor<13xf32>, tensor<13xf32>, tensor<13xf32>, tensor<13xf32>)
  // Replicated MultiSlice -> must not lower to _SPMDInternalOp_MultiSlice.
  %ms_rep:3 = "enzymexla.multi_slice"(%replicated) {dimension = 0 : i32, amount = 2 : i32, start_indices = array<i64: 0>, limit_indices = array<i64: 8>, strides = array<i64: 1>, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>)
  // Constant-tree MultiSlice -> must not lower to _SPMDInternalOp_MultiSlice.
  %ms_cst:3 = "enzymexla.multi_slice"(%cst_tree) {dimension = 0 : i32, amount = 2 : i32, start_indices = array<i64: 0>, limit_indices = array<i64: 8>, strides = array<i64: 1>, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>)
  // Sharded while block argument MultiSlice -> lowers to _SPMDInternalOp_MultiSlice.
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %init_out = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<0.0> : tensor<8xf32>
  %wres:3 = stablehlo.while(%i = %c0, %it = %sharded, %out = %init_out) : tensor<i32>, tensor<10xf32>, tensor<8xf32>
    cond {
      %cond = stablehlo.compare LT, %i, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %ms_ok:3 = "enzymexla.multi_slice"(%it) {dimension = 0 : i32, amount = 2 : i32, start_indices = array<i64: 0>, limit_indices = array<i64: 8>, strides = array<i64: 1>, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<10xf32>) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>)
      %nit = stablehlo.negate %it {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : tensor<10xf32>
      stablehlo.return %ni, %nit, %ms_ok#0 : tensor<i32>, tensor<10xf32>, tensor<8xf32>
    }
  return %mp_rep#0, %mp_cst#0, %mp_oob#0, %ms_rep#0, %ms_cst#0, %wres#2 : tensor<11xf32>, tensor<11xf32>, tensor<13xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func.func @multipad_and_multislice_guards
// CHECK-NOT: _SPMDInternalOp_MultiPad
// CHECK: %[[CST:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} dense<1.000000e+00> : tensor<10xf32>
// CHECK: "enzymexla.multi_pad"(%arg0
// CHECK: "enzymexla.multi_pad"(%[[CST]]
// CHECK: "enzymexla.multi_pad"(%arg1
// CHECK: "enzymexla.multi_slice"(%arg0
// CHECK: "enzymexla.multi_slice"(%[[CST]]
// CHECK: stablehlo.while(%{{.+}} = %{{.+}}, %[[IT:.+]] = %arg1, %{{.+}} = %{{.+}})
// CHECK: do {
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiSlice(%[[IT]]) {backend_config = "dimension=0,amount=2,start_indices=[0],limit_indices=[8],strides=[1],bufferize=0"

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

// -----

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
