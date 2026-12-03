// RUN: enzymexlamlir-opt --split-input-file --distributed-rank-argument %s | FileCheck %s --implicit-check-not=partition_id --implicit-check-not=replica_id
// RUN: enzymexlamlir-opt --split-input-file --distributed-rank-argument --distributed-rank-argument %s | FileCheck %s --implicit-check-not=partition_id --implicit-check-not=replica_id

// distributed-rank-argument turns the device-id ops of an export into a rank
// argument. Each case is a hand-written module in distributed-to-stablehlo's
// form, named for what it tests. No device-id op is left (the implicit
// CHECK-NOTs). The second RUN line checks that the pass is idempotent.

// The entry form: @main takes the global rank tiled one element per device and
// enters it like any argument; @main_per_device reshapes its element once to
// the scalar every partition_id read.
// CHECK-LABEL: module @rank_argument_entry
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}
// CHECK-SAME: %[[GLOBAL_RANK:.*]]: tensor<4xui32> {distributed.device_rank, mhlo.sharding = "{devices=[4]<=[4]}"})
// CHECK: %[[LOCAL_X:.*]] = stablehlo.custom_call @SPMDFullToShardShape
// CHECK: %[[ANNOTATED:.*]] = stablehlo.custom_call @Sharding(%[[GLOBAL_RANK]]) {{.*}}mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<4xui32>) -> tensor<4xui32>
// CHECK: %[[LOCAL_RANK:.*]] = stablehlo.custom_call @SPMDFullToShardShape(%[[ANNOTATED]]) {{.*}}mhlo.sharding = "{manual}"} : (tensor<4xui32>) -> tensor<1xui32>
// CHECK: call @main_per_device(%[[LOCAL_X]], %[[LOCAL_RANK]])
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[RANK:[^:]*]]: tensor<1xui32> {distributed.device_rank})
// CHECK-NEXT: %[[ID:.*]] = stablehlo.reshape %[[RANK]] : (tensor<1xui32>) -> tensor<ui32>
// CHECK: stablehlo.convert %[[ID]]
// CHECK: stablehlo.convert %[[ID]]
module @rank_argument_entry attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
    %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<8xf32>) -> tensor<8xf32>
    %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<8xf32>) -> tensor<2xf32>
    %2 = call @main_per_device(%1) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = stablehlo.custom_call @Sharding(%2) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<2xf32>) -> tensor<8xf32>
    return %4 : tensor<8xf32>
  }
  func.func private @main_per_device(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    %1 = stablehlo.convert %0 : (tensor<ui32>) -> tensor<f32>
    %2 = stablehlo.partition_id : tensor<ui32>
    %3 = stablehlo.convert %2 : (tensor<ui32>) -> tensor<f32>
    %4 = stablehlo.add %1, %3 : tensor<f32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %6 = stablehlo.add %arg0, %5 : tensor<2xf32>
    return %6 : tensor<2xf32>
  }
}

// -----

// A callee called twice, a callee of a callee and a recursive callee: each
// takes the scalar rank, and every call passes it on. A callee that doesn't
// read the rank keeps its signature.
// CHECK-LABEL: module @rank_argument_callee
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[RANK:[^:]*]]: tensor<1xui32> {distributed.device_rank})
// CHECK-NEXT: %[[ID:.*]] = stablehlo.reshape %[[RANK]]
// CHECK: call @outer(%{{.*}}, %[[ID]])
// CHECK: call @outer(%{{.*}}, %[[ID]])
// CHECK: call @no_rank(%{{[^,]*}}) :
// CHECK-LABEL: func.func private @outer(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[OUTER_ID:.*]]: tensor<ui32>)
// CHECK: call @inner(%{{.*}}, %[[OUTER_ID]])
// CHECK-LABEL: func.func private @inner(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[INNER_ID:.*]]: tensor<ui32>)
// CHECK: stablehlo.convert %[[INNER_ID]]
// CHECK: call @inner(%{{.*}}, %[[INNER_ID]])
// CHECK-LABEL: func.func private @no_rank(
// CHECK-SAME: %{{.*}}: tensor<2xf32>) -> tensor<2xf32>
module @rank_argument_callee attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
    %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<8xf32>) -> tensor<8xf32>
    %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<8xf32>) -> tensor<2xf32>
    %2 = call @main_per_device(%1) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = stablehlo.custom_call @Sharding(%2) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<2xf32>) -> tensor<8xf32>
    return %4 : tensor<8xf32>
  }
  func.func private @main_per_device(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = call @outer(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    %1 = call @outer(%0) : (tensor<2xf32>) -> tensor<2xf32>
    %2 = call @no_rank(%1) : (tensor<2xf32>) -> tensor<2xf32>
    return %2 : tensor<2xf32>
  }
  func.func private @outer(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = call @inner(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    return %0 : tensor<2xf32>
  }
  func.func private @inner(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    %1 = stablehlo.convert %0 : (tensor<ui32>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %3 = stablehlo.add %arg0, %2 : tensor<2xf32>
    %c0 = stablehlo.constant dense<0.0> : tensor<f32>
    %4 = stablehlo.compare GT, %1, %c0 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %5 = "stablehlo.if"(%4) ({
      %6 = func.call @inner(%3) : (tensor<2xf32>) -> tensor<2xf32>
      stablehlo.return %6 : tensor<2xf32>
    }, {
      stablehlo.return %3 : tensor<2xf32>
    }) : (tensor<i1>) -> tensor<2xf32>
    return %5 : tensor<2xf32>
  }
  func.func private @no_rank(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    return %arg0 : tensor<2xf32>
  }
}

// -----

// A reader reached through two callers, and mutually recursive readers whose
// call sits in a stablehlo.if: every caller takes the scalar rank and passes it
// on.
// CHECK-LABEL: module @rank_argument_shared_and_mutual_callees
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[RANK:[^:]*]]: tensor<1xui32> {distributed.device_rank})
// CHECK-NEXT: %[[ID:.*]] = stablehlo.reshape %[[RANK]]
// CHECK: call @first(%{{.*}}, %[[ID]])
// CHECK: call @second(%{{.*}}, %[[ID]])
// CHECK-LABEL: func.func private @first(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[FIRST_ID:.*]]: tensor<ui32>)
// CHECK: call @shared(%{{.*}}, %[[FIRST_ID]])
// CHECK-LABEL: func.func private @second(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[SECOND_ID:.*]]: tensor<ui32>)
// CHECK: call @shared(%{{.*}}, %[[SECOND_ID]])
// CHECK: call @mutual_if(%{{.*}}, %[[SECOND_ID]])
// CHECK-LABEL: func.func private @mutual_if(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[IF_ID:.*]]: tensor<ui32>)
// CHECK: stablehlo.if
// CHECK: call @mutual_reader(%{{.*}}, %[[IF_ID]])
// CHECK-LABEL: func.func private @mutual_reader(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[READER_ID:.*]]: tensor<ui32>)
// CHECK: stablehlo.convert %[[READER_ID]]
// CHECK: call @mutual_if(%{{.*}}, %[[READER_ID]])
// CHECK-LABEL: func.func private @shared(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %[[SHARED_ID:.*]]: tensor<ui32>)
// CHECK: stablehlo.convert %[[SHARED_ID]]
module @rank_argument_shared_and_mutual_callees attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
    %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<8xf32>) -> tensor<8xf32>
    %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<8xf32>) -> tensor<2xf32>
    %2 = call @main_per_device(%1) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = stablehlo.custom_call @Sharding(%2) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<2xf32>) -> tensor<8xf32>
    return %4 : tensor<8xf32>
  }
  func.func private @main_per_device(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = call @first(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    %1 = call @second(%0) : (tensor<2xf32>) -> tensor<2xf32>
    return %1 : tensor<2xf32>
  }
  func.func private @first(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = call @shared(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    return %0 : tensor<2xf32>
  }
  func.func private @second(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = call @shared(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
    %1 = call @mutual_if(%0) : (tensor<2xf32>) -> tensor<2xf32>
    return %1 : tensor<2xf32>
  }
  func.func private @mutual_if(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %true = stablehlo.constant dense<true> : tensor<i1>
    %0 = "stablehlo.if"(%true) ({
      %1 = func.call @mutual_reader(%arg0) : (tensor<2xf32>) -> tensor<2xf32>
      stablehlo.return %1 : tensor<2xf32>
    }, {
      stablehlo.return %arg0 : tensor<2xf32>
    }) : (tensor<i1>) -> tensor<2xf32>
    return %0 : tensor<2xf32>
  }
  func.func private @mutual_reader(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    %1 = stablehlo.convert %0 : (tensor<ui32>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %3 = call @mutual_if(%2) : (tensor<2xf32>) -> tensor<2xf32>
    return %3 : tensor<2xf32>
  }
  func.func private @shared(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    %1 = stablehlo.convert %0 : (tensor<ui32>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %3 = stablehlo.add %arg0, %2 : tensor<2xf32>
    return %3 : tensor<2xf32>
  }
}

// -----

// A partition_id and a call of a rank reader inside a stablehlo.while body
// read the enclosing function's rank, which the body captures.
// CHECK-LABEL: module @rank_argument_nested_region
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[RANK:[^:]*]]: tensor<1xui32> {distributed.device_rank})
// CHECK-NEXT: %[[ID:.*]] = stablehlo.reshape %[[RANK]]
// CHECK: stablehlo.while
// CHECK: stablehlo.convert %[[ID]]
// CHECK: call @reader(%{{.*}}, %[[ID]])
// CHECK-LABEL: func.func private @reader(
// CHECK-SAME: %{{.*}}: tensor<2xf32>, %{{.*}}: tensor<ui32>)
module @rank_argument_nested_region attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
    %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<8xf32>) -> tensor<8xf32>
    %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<8xf32>) -> tensor<2xf32>
    %2 = call @main_per_device(%1) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = stablehlo.custom_call @Sharding(%2) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<2xf32>) -> tensor<8xf32>
    return %4 : tensor<8xf32>
  }
  func.func private @main_per_device(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c3 = stablehlo.constant dense<3> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %0:2 = stablehlo.while(%iter = %c0, %value = %arg0) : tensor<i64>, tensor<2xf32>
     cond {
      %1 = stablehlo.compare LT, %iter, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %1 : tensor<i1>
    } do {
      %1 = stablehlo.partition_id : tensor<ui32>
      %2 = stablehlo.convert %1 : (tensor<ui32>) -> tensor<f32>
      %3 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<2xf32>
      %4 = stablehlo.add %value, %3 : tensor<2xf32>
      %5 = func.call @reader(%4) : (tensor<2xf32>) -> tensor<2xf32>
      %6 = stablehlo.add %iter, %c1 : tensor<i64>
      stablehlo.return %6, %5 : tensor<i64>, tensor<2xf32>
    }
    return %0#1 : tensor<2xf32>
  }
  func.func private @reader(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    %1 = stablehlo.convert %0 : (tensor<ui32>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %3 = stablehlo.multiply %arg0, %2 : tensor<2xf32>
    return %3 : tensor<2xf32>
  }
}

// -----

// With one replica, replica_id is the constant 0. It needs no argument.
// CHECK-LABEL: module @rank_argument_replica_id
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) ->
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %{{.*}}: tensor<2xf32>) -> tensor<2xf32>
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<ui32>
// CHECK: stablehlo.convert %[[ZERO]]
module @rank_argument_replica_id attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
    %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<8xf32>) -> tensor<8xf32>
    %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<8xf32>) -> tensor<2xf32>
    %2 = call @main_per_device(%1) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = stablehlo.custom_call @Sharding(%2) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<2xf32>) -> tensor<8xf32>
    return %4 : tensor<8xf32>
  }
  func.func private @main_per_device(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.replica_id : tensor<ui32>
    %1 = stablehlo.convert %0 : (tensor<ui32>) -> tensor<f32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %3 = stablehlo.add %arg0, %2 : tensor<2xf32>
    return %3 : tensor<2xf32>
  }
}

// -----

// A module that reads no device id is left unchanged: no argument is added.
// CHECK-LABEL: module @no_rank_argument_without_device_id
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) ->
// CHECK-NOT: device_rank
// CHECK: call @main_per_device(%{{[^,]*}}) : (tensor<2xf32>) -> tensor<2xf32>
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %{{.*}}: tensor<2xf32>) -> tensor<2xf32>
module @no_rank_argument_without_device_id attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
    %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<8xf32>) -> tensor<8xf32>
    %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<8xf32>) -> tensor<2xf32>
    %2 = call @main_per_device(%1) : (tensor<2xf32>) -> tensor<2xf32>
    %3 = stablehlo.custom_call @Sharding(%2) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<2xf32>) -> tensor<2xf32>
    %4 = stablehlo.custom_call @SPMDShardToFullShape(%3) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<2xf32>) -> tensor<8xf32>
    return %4 : tensor<8xf32>
  }
  func.func private @main_per_device(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %0 = stablehlo.negate %arg0 : tensor<2xf32>
    return %0 : tensor<2xf32>
  }
}
