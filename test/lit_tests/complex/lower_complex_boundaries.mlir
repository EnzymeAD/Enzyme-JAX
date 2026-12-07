// RUN: enzymexlamlir-opt --split-input-file --lower-complex-operations="concat-dimension=first pack-function-boundaries=true" %s | FileCheck %s --check-prefix=FIRST --implicit-check-not=complex
// RUN: enzymexlamlir-opt --split-input-file --lower-complex-operations="concat-dimension=last pack-function-boundaries=true" %s | FileCheck %s --check-prefix=LAST --implicit-check-not=complex
// RUN: enzymexlamlir-opt --split-input-file --lower-complex-operations="concat-dimension=last" %s | FileCheck %s --check-prefix=DEFAULT

// Arguments, results and calls take the packed type. By default the boundary
// stays complex.
// FIRST-LABEL: func.func private @boundary_callee(
// FIRST-SAME: %[[A:[^:]*]]: tensor<2x4xf32>, %[[B:[^:]*]]: tensor<2x4xf32>) -> tensor<2x4xf32>
// FIRST: %[[R:.*]] = stablehlo.concatenate {{.*}} -> tensor<2x4xf32>
// FIRST: return %[[R]] : tensor<2x4xf32>
// FIRST-LABEL: func.func @boundary_caller(
// FIRST-SAME: %[[A:[^:]*]]: tensor<2x4xf32>, %[[B:[^:]*]]: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<4xf32>)
// FIRST: %[[C:.*]] = call @boundary_callee(%[[A]], %[[B]]) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
// FIRST: %[[RE:.*]] = stablehlo.slice %[[A]] [0:1, 0:4]
// FIRST: %[[RE1:.*]] = stablehlo.reshape %[[RE]] : (tensor<1x4xf32>) -> tensor<4xf32>
// FIRST: return %[[C]], %[[RE1]]
// LAST-LABEL: func.func private @boundary_callee(
// LAST-SAME: %[[A:[^:]*]]: tensor<4x2xf32>, %[[B:[^:]*]]: tensor<4x2xf32>) -> tensor<4x2xf32>
// LAST-LABEL: func.func @boundary_caller(
// LAST-SAME: %[[A:[^:]*]]: tensor<4x2xf32>, %[[B:[^:]*]]: tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4xf32>)
// LAST: %[[C:.*]] = call @boundary_callee(%[[A]], %[[B]]) : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
// LAST: %[[RE:.*]] = stablehlo.slice %[[A]] [0:4, 0:1]
// LAST: %[[RE1:.*]] = stablehlo.reshape %[[RE]] : (tensor<4x1xf32>) -> tensor<4xf32>
// LAST: return %[[C]], %[[RE1]]
// DEFAULT-LABEL: func.func private @boundary_callee(
// DEFAULT-SAME: tensor<4xcomplex<f32>>, %{{.*}}: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
// DEFAULT: stablehlo.complex
// DEFAULT-LABEL: func.func @boundary_caller(
// DEFAULT: call @boundary_callee(%{{.*}}, %{{.*}}) : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
// DEFAULT: stablehlo.real
func.func private @boundary_callee(%arg0: tensor<4xcomplex<f32>>, %arg1: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

func.func @boundary_caller(%arg0: tensor<4xcomplex<f32>>, %arg1: tensor<4xcomplex<f32>>) -> (tensor<4xcomplex<f32>>, tensor<4xf32>) {
  %0 = call @boundary_callee(%arg0, %arg1) : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %1 = stablehlo.real %arg0 : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
  return %0, %1 : tensor<4xcomplex<f32>>, tensor<4xf32>
}

// -----

// An argument returned unchanged and a result built by stablehlo.complex are
// packed too.
// FIRST-LABEL: func.func @boundary_passthrough(
// FIRST-SAME: %[[A:[^:]*]]: tensor<3xf32>, %[[B:[^:]*]]: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>)
// FIRST: %[[RE:.*]] = stablehlo.reshape %[[A]] : (tensor<3xf32>) -> tensor<1x3xf32>
// FIRST: %[[P:.*]] = stablehlo.concatenate %[[RE]], %{{.*}}, dim = 0
// FIRST: return %[[B]], %[[P]] : tensor<2x3xf32>, tensor<2x3xf32>
// LAST-LABEL: func.func @boundary_passthrough(
// LAST-SAME: %[[A:[^:]*]]: tensor<3xf32>, %[[B:[^:]*]]: tensor<3x2xf32>) -> (tensor<3x2xf32>, tensor<3x2xf32>)
// LAST: %[[RE:.*]] = stablehlo.reshape %[[A]] : (tensor<3xf32>) -> tensor<3x1xf32>
// LAST: %[[P:.*]] = stablehlo.concatenate %[[RE]], %{{.*}}, dim = 1
// LAST: return %[[B]], %[[P]] : tensor<3x2xf32>, tensor<3x2xf32>
// DEFAULT-LABEL: func.func @boundary_passthrough(
// DEFAULT-SAME: -> (tensor<3xcomplex<f32>>, tensor<3xcomplex<f32>>)
// DEFAULT: %[[C:.*]] = stablehlo.complex
// DEFAULT: return %{{.*}}, %[[C]]
func.func @boundary_passthrough(%re: tensor<3xf32>, %z: tensor<3xcomplex<f32>>) -> (tensor<3xcomplex<f32>>, tensor<3xcomplex<f32>>) {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<3xf32>
  %c = stablehlo.complex %re, %zero : tensor<3xcomplex<f32>>
  return %z, %c : tensor<3xcomplex<f32>>, tensor<3xcomplex<f32>>
}

// -----

// A declaration's signature is packed, and calls of it match.
// FIRST-LABEL: func.func private @boundary_declaration(tensor<2x5xf32>) -> tensor<2x5xf32>
// FIRST-LABEL: func.func @boundary_declaration_caller(
// FIRST: call @boundary_declaration(%{{.*}}) : (tensor<2x5xf32>) -> tensor<2x5xf32>
// LAST-LABEL: func.func private @boundary_declaration(tensor<5x2xf32>) -> tensor<5x2xf32>
// LAST-LABEL: func.func @boundary_declaration_caller(
// LAST: call @boundary_declaration(%{{.*}}) : (tensor<5x2xf32>) -> tensor<5x2xf32>
// DEFAULT-LABEL: func.func private @boundary_declaration(tensor<5xcomplex<f32>>) -> tensor<5xcomplex<f32>>
func.func private @boundary_declaration(tensor<5xcomplex<f32>>) -> tensor<5xcomplex<f32>>

func.func @boundary_declaration_caller(%arg0: tensor<5xcomplex<f32>>) -> tensor<5xcomplex<f32>> {
  %0 = call @boundary_declaration(%arg0) : (tensor<5xcomplex<f32>>) -> tensor<5xcomplex<f32>>
  return %0 : tensor<5xcomplex<f32>>
}

// -----

// An sdy.sharding on a packed value gets a replicated entry at the pair
// dimension.
// FIRST-LABEL: func.func @boundary_sdy_sharding(
// FIRST-SAME: sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>
// FIRST-SAME: sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>
// LAST-LABEL: func.func @boundary_sdy_sharding(
// LAST-SAME: sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>
// LAST-SAME: sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>
sdy.mesh @mesh = <["x"=2]>
func.func @boundary_sdy_sharding(%arg0: tensor<4x8xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x8xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  %0 = stablehlo.add %arg0, %arg0 : tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// Attributes that name no dimension pass through unchanged.
// FIRST-LABEL: func.func @boundary_rank_agnostic_attributes(
// FIRST-SAME: tensor<2x4xf32> {mhlo.sharding = "{replicated}"}
// FIRST-SAME: (tensor<2x4xf32> {jax.result_info = "result", mhlo.sharding = "{maximal device=0}"})
// LAST-LABEL: func.func @boundary_rank_agnostic_attributes(
// LAST-SAME: tensor<4x2xf32> {mhlo.sharding = "{replicated}"}
// LAST-SAME: (tensor<4x2xf32> {jax.result_info = "result", mhlo.sharding = "{maximal device=0}"})
func.func @boundary_rank_agnostic_attributes(%arg0: tensor<4xcomplex<f32>> {mhlo.sharding = "{replicated}"}) -> (tensor<4xcomplex<f32>> {jax.result_info = "result", mhlo.sharding = "{maximal device=0}"}) {
  %0 = stablehlo.add %arg0, %arg0 : tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

// -----

// A shard_map-style entry: the tiled shardings of @main's arguments and
// results get an unsplit pair dimension, and the private functions it reaches
// through calls take and return packed values.
// FIRST-LABEL: func.func private @fft_like(
// FIRST-SAME: tensor<2x4x2xf32>) -> tensor<2x4x2xf32>
// FIRST-LABEL: func.func private @per_device_entry(
// FIRST-SAME: %[[A:[^:]*]]: tensor<2x4x2xf32>) -> tensor<2x4x2xf32>
// FIRST: call @fft_like(%[[A]]) : (tensor<2x4x2xf32>) -> tensor<2x4x2xf32>
// FIRST-LABEL: func.func @main_tiled_sharding(
// FIRST-SAME: tensor<2x4x8xf32> {mhlo.sharding = "{devices=[1,1,4]<=[4]}"}
// FIRST-SAME: -> (tensor<2x4x8xf32> {{.*}}mhlo.sharding = "{devices=[1,2,1,2]<=[4] last_tile_dim_replicate}"})
// FIRST: call @per_device_entry(%{{.*}}) : (tensor<2x4x2xf32>) -> tensor<2x4x2xf32>
// LAST-LABEL: func.func private @fft_like(
// LAST-SAME: tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
// LAST-LABEL: func.func private @per_device_entry(
// LAST-SAME: %[[A:[^:]*]]: tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
// LAST: call @fft_like(%[[A]]) : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
// LAST-LABEL: func.func @main_tiled_sharding(
// LAST-SAME: tensor<4x8x2xf32> {mhlo.sharding = "{devices=[1,4,1]<=[4]}"}
// LAST-SAME: -> (tensor<4x8x2xf32> {{.*}}mhlo.sharding = "{devices=[2,1,1,2]<=[4] last_tile_dim_replicate}"})
// LAST: call @per_device_entry(%{{.*}}) : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
func.func private @fft_like(%arg0: tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>> {
  %0 = stablehlo.multiply %arg0, %arg0 : tensor<4x2xcomplex<f32>>
  return %0 : tensor<4x2xcomplex<f32>>
}

func.func private @per_device_entry(%arg0: tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>> {
  %0 = call @fft_like(%arg0) : (tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  return %0 : tensor<4x2xcomplex<f32>>
}

func.func @main_tiled_sharding(%arg0: tensor<4x8xcomplex<f32>> {mhlo.sharding = "{devices=[1,4]<=[4]}"}) -> (tensor<4x8xcomplex<f32>> {jax.result_info = "result[0]", mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"}) {
  %0 = stablehlo.custom_call @Sharding(%arg0) {mhlo.sharding = "{devices=[1,4]<=[4]}"} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {mhlo.sharding = "{manual}"} : (tensor<4x8xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  %2 = func.call @per_device_entry(%1) : (tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  %3 = stablehlo.custom_call @Sharding(%2) {mhlo.sharding = "{manual}"} : (tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {mhlo.sharding = "{devices=[1,4]<=[4]}"} : (tensor<4x2xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %4 : tensor<4x8xcomplex<f32>>
}

// -----

// An mhlo.copy between an argument and a call moves the packed value. By
// default it keeps its complex type, as the argument and the call do.
// FIRST-LABEL: func.func @boundary_copy(
// FIRST-SAME: %[[A:[^:]*]]: tensor<2x4xf32>
// FIRST: %[[C:.*]] = mhlo.copy %[[A]] : tensor<2x4xf32>
// FIRST: call @boundary_copy_callee(%[[C]]) : (tensor<2x4xf32>) -> tensor<2x4xf32>
// LAST-LABEL: func.func @boundary_copy(
// LAST-SAME: %[[A:[^:]*]]: tensor<4x2xf32>
// LAST: %[[C:.*]] = mhlo.copy %[[A]] : tensor<4x2xf32>
// LAST: call @boundary_copy_callee(%[[C]]) : (tensor<4x2xf32>) -> tensor<4x2xf32>
// DEFAULT-LABEL: func.func @boundary_copy(
// DEFAULT: mhlo.copy %{{.*}} : tensor<4xcomplex<f32>>
func.func private @boundary_copy_callee(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  return %arg0 : tensor<4xcomplex<f32>>
}

func.func @boundary_copy(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %0 = mhlo.copy %arg0 : tensor<4xcomplex<f32>>
  %1 = call @boundary_copy_callee(%0) : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %1 : tensor<4xcomplex<f32>>
}

// -----

// The SPMD partitioner's sharding markers move the packed value, their
// sharding leaving the pair dimension unsplit. By default they keep their
// complex types, as the argument and the call they connect do.
// FIRST-LABEL: func.func @sharding_markers(
// FIRST: stablehlo.custom_call @Sharding(%{{.*}}) {mhlo.sharding = "{devices=[1,2,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
// FIRST: stablehlo.custom_call @SPMDFullToShardShape(%{{.*}}) {mhlo.sharding = "{manual}"} : (tensor<2x4x4xf32>) -> tensor<2x2x4xf32>
// FIRST: stablehlo.custom_call @Sharding(%{{.*}}) {mhlo.sharding = "{manual}"} : (tensor<2x2x4xf32>) -> tensor<2x2x4xf32>
// FIRST: stablehlo.custom_call @SPMDShardToFullShape(%{{.*}}) {mhlo.sharding = "{devices=[1,2,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<2x2x4xf32>) -> tensor<2x4x4xf32>
// LAST-LABEL: func.func @sharding_markers(
// LAST: stablehlo.custom_call @Sharding(%{{.*}}) {mhlo.sharding = "{devices=[2,1,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<4x4x2xf32>) -> tensor<4x4x2xf32>
// LAST: stablehlo.custom_call @SPMDFullToShardShape(%{{.*}}) {mhlo.sharding = "{manual}"} : (tensor<4x4x2xf32>) -> tensor<2x4x2xf32>
// LAST: stablehlo.custom_call @Sharding(%{{.*}}) {mhlo.sharding = "{manual}"} : (tensor<2x4x2xf32>) -> tensor<2x4x2xf32>
// LAST: stablehlo.custom_call @SPMDShardToFullShape(%{{.*}}) {mhlo.sharding = "{devices=[2,1,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<2x4x2xf32>) -> tensor<4x4x2xf32>
// DEFAULT-LABEL: func.func @sharding_markers(
// DEFAULT: stablehlo.custom_call @Sharding(%{{.*}}) {mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
// DEFAULT: stablehlo.custom_call @SPMDShardToFullShape(%{{.*}}) {mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<2x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
func.func private @per_device(%arg0: tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>> {
  %0 = stablehlo.add %arg0, %arg0 : tensor<2x4xcomplex<f32>>
  return %0 : tensor<2x4xcomplex<f32>>
}

func.func @sharding_markers(%arg0: tensor<4x4xcomplex<f32>> {mhlo.sharding = "{replicated}"}) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.custom_call @Sharding(%arg0) {mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {mhlo.sharding = "{manual}"} : (tensor<4x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
  %2 = func.call @per_device(%1) : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
  %3 = stablehlo.custom_call @Sharding(%2) {mhlo.sharding = "{manual}"} : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
  %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"} : (tensor<2x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %4 : tensor<4x4xcomplex<f32>>
}

// -----

// A marker's unconstrained dimensions move past a leading pair dimension.
// FIRST-LABEL: func.func @sharding_marker_unspecified_dims(
// FIRST: stablehlo.custom_call @Sharding(%{{.*}}) {backend_config = "unspecified_dims=[2]", mhlo.sharding = "{devices=[1,2,1]<=[2]}"} : (tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
// LAST-LABEL: func.func @sharding_marker_unspecified_dims(
// LAST: stablehlo.custom_call @Sharding(%{{.*}}) {backend_config = "unspecified_dims=[1]", mhlo.sharding = "{devices=[2,1,1]<=[2]}"} : (tensor<4x8x2xf32>) -> tensor<4x8x2xf32>
// DEFAULT-LABEL: func.func @sharding_marker_unspecified_dims(
// DEFAULT: stablehlo.custom_call @Sharding(%{{.*}}) {backend_config = "unspecified_dims=[1]", mhlo.sharding = "{devices=[2,1]<=[2]}"} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
func.func @sharding_marker_unspecified_dims(%arg0: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "unspecified_dims=[1]", mhlo.sharding = "{devices=[2,1]<=[2]}"} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
