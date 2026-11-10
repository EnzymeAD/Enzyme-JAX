// RUN: enzymexlamlir-opt %s --sink-kernel-boundary-values -split-input-file | FileCheck %s

// A constant yielded by a kernel to a single consumer moves into that
// consumer, and the producer it empties is erased.
// CHECK-LABEL: func.func @sinks_constant
// CHECK-NOT: distributed.DistributedKernel
// CHECK: %[[K:.*]] = distributed.DistributedKernel () <
// CHECK-NEXT: -> (tensor<8xf32>)
// CHECK-NEXT: axes ()
// CHECK-NEXT: %[[CST:.*]] = stablehlo.constant
// CHECK-NEXT: stablehlo.multiply %[[CST]], %[[CST]]
// CHECK-NOT: distributed.DistributedKernel
func.func @sinks_constant() -> tensor<8xf32> {
  %k1 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    %cst = stablehlo.constant dense<2.0> : tensor<8xf32>
    distributed.DistributedYield (%cst : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>):
    %m = stablehlo.multiply %b, %b : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  return %k2 : tensor<8xf32>
}

// -----

// A constant read by two consumer kernels stays in its producer: sinking it
// would compute it once per consumer.
// CHECK-LABEL: func.func @keeps_constant_with_two_consumers
// CHECK: %[[K1:.*]] = distributed.DistributedKernel () <
// CHECK: stablehlo.constant
// CHECK: distributed.DistributedKernel (%[[K1]] : tensor<8xf32>)
// CHECK: distributed.DistributedKernel (%[[K1]] : tensor<8xf32>)
func.func @keeps_constant_with_two_consumers() -> tensor<8xf32> {
  %k1 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    %cst = stablehlo.constant dense<2.0> : tensor<8xf32>
    distributed.DistributedYield (%cst : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>):
    %m = stablehlo.multiply %b, %b : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  %k3 = distributed.DistributedKernel (%k1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%c: tensor<8xf32>):
    %n = stablehlo.negate %c : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
  %sum = stablehlo.add %k2, %k3 : tensor<8xf32>
  return %sum : tensor<8xf32>
}

// -----

// A constant the producer also reads itself stays in the producer: the
// consumer would otherwise recompute it.
// CHECK-LABEL: func.func @keeps_constant_read_by_producer
// CHECK: %[[K1:.*]]:2 = distributed.DistributedKernel (%{{.*}} : tensor<8xf32>) <
// CHECK: distributed.DistributedKernel (%[[K1]]#1 : tensor<8xf32>)
func.func @keeps_constant_read_by_producer(%in: tensor<8xf32>) -> tensor<8xf32> {
  %k1:2 = distributed.DistributedKernel (%in : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>, tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<8xf32>):
    %cst = stablehlo.constant dense<0.0> : tensor<8xf32>
    %s = stablehlo.add %a, %cst : tensor<8xf32>
    distributed.DistributedYield (%s : tensor<8xf32>, %cst : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1#1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>):
    %m = stablehlo.multiply %b, %b : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  %sum = stablehlo.add %k1#0, %k2 : tensor<8xf32>
  return %sum : tensor<8xf32>
}

// -----

// A pure op (here, a self-multiply) reachable only from a kernel's own
// argument, standing in for a transpose of a weight argument, moves into the
// consuming kernel's body, built from that kernel's own copy of the same
// argument: the argument is already, by SSA identity, one of the consumer's
// operands, so nothing new crosses the kernel boundary.
// CHECK-LABEL: func.func @sinks_arg_only_pure_chain
// CHECK: %[[K1:.*]] = distributed.DistributedKernel (%[[W:.*]] : tensor<8xf32>) <
// CHECK-NEXT: -> (tensor<8xf32>)
// CHECK: stablehlo.negate
// CHECK: %[[K2:.*]] = distributed.DistributedKernel (%[[W]] : tensor<8xf32>) <
// CHECK-NEXT: -> (tensor<8xf32>)
// CHECK: ^bb0(%[[WB:.*]]: tensor<8xf32>):
// CHECK-NEXT: %[[SQ:.*]] = stablehlo.multiply %[[WB]], %[[WB]]
// CHECK-NEXT: stablehlo.subtract %[[SQ]], %[[WB]]
// CHECK: stablehlo.add %[[K1]], %[[K2]]
func.func @sinks_arg_only_pure_chain(%w: tensor<8xf32>) -> tensor<8xf32> {
  %k1:2 = distributed.DistributedKernel (%w : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>, tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%wa: tensor<8xf32>):
    %neg = stablehlo.negate %wa : tensor<8xf32>
    %sq = stablehlo.multiply %wa, %wa : tensor<8xf32>
    distributed.DistributedYield (%neg : tensor<8xf32>, %sq : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%w : tensor<8xf32>, %k1#1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%wb: tensor<8xf32>, %sqb: tensor<8xf32>):
    %r = stablehlo.subtract %sqb, %wb : tensor<8xf32>
    distributed.DistributedYield (%r : tensor<8xf32>)
  }
  %out = stablehlo.add %k1#0, %k2 : tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

// A cross-kernel value that is also read elsewhere (here the first kernel's
// result feeds the second kernel and a plain op) must stay a real operand:
// sinking it into the second kernel would duplicate its computation.
// Neither kernel's operand list changes.
// CHECK-LABEL: func.func @keeps_real_cross_kernel_dependency
// CHECK: %[[K1:.*]] = distributed.DistributedKernel (%{{.*}} : tensor<8xf32>)
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<8xf32>, %[[K1]] : tensor<8xf32>)
func.func @keeps_real_cross_kernel_dependency(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  %k1 = distributed.DistributedKernel (%a : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%aa: tensor<8xf32>):
    %s = stablehlo.multiply %aa, %aa : tensor<8xf32>
    distributed.DistributedYield (%s : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%b : tensor<8xf32>, %k1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%bb: tensor<8xf32>, %sb: tensor<8xf32>):
    %r = stablehlo.add %bb, %sb : tensor<8xf32>
    distributed.DistributedYield (%r : tensor<8xf32>)
  }
  %out = stablehlo.add %k2, %k1 : tensor<8xf32>
  return %out : tensor<8xf32>
}

// -----

// A chain that depends only on a function-level value and is read by exactly
// one later kernel is moved into that kernel, which gains the function-level
// value as a new operand; nothing is duplicated and the emptied producer is
// erased.
// CHECK-LABEL: func.func @moves_private_chain_with_new_operand
// CHECK-NOT: distributed.DistributedKernel
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<8xf32>, %{{.*}} : tensor<8xf32>)
// CHECK: stablehlo.multiply
// CHECK: stablehlo.add
// CHECK-NOT: distributed.DistributedKernel
func.func @moves_private_chain_with_new_operand(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  %k1 = distributed.DistributedKernel (%a : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%aa: tensor<8xf32>):
    %s = stablehlo.multiply %aa, %aa : tensor<8xf32>
    distributed.DistributedYield (%s : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%b : tensor<8xf32>, %k1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%bb: tensor<8xf32>, %sb: tensor<8xf32>):
    %r = stablehlo.add %bb, %sb : tensor<8xf32>
    distributed.DistributedYield (%r : tensor<8xf32>)
  }
  return %k2 : tensor<8xf32>
}

// -----

// A chain yielded at two result indices read by two consumers is a shared
// value: it stays in the producer.
// CHECK-LABEL: func.func @keeps_chain_yielded_twice
// CHECK: %[[K1:.*]]:2 = distributed.DistributedKernel () <
// CHECK: stablehlo.exponential
// CHECK: distributed.DistributedKernel (%[[K1]]#0 : tensor<8xf32>)
// CHECK: distributed.DistributedKernel (%[[K1]]#1 : tensor<8xf32>)
func.func @keeps_chain_yielded_twice() -> tensor<8xf32> {
  %k1:2 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
      -> (tensor<8xf32>, tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    %cst = stablehlo.constant dense<2.0> : tensor<8xf32>
    %e = stablehlo.exponential %cst : tensor<8xf32>
    distributed.DistributedYield (%e : tensor<8xf32>, %e : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1#0 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>):
    %m = stablehlo.multiply %b, %b : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  %k3 = distributed.DistributedKernel (%k1#1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%c: tensor<8xf32>):
    %n = stablehlo.negate %c : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
  %sum = stablehlo.add %k2, %k3 : tensor<8xf32>
  return %sum : tensor<8xf32>
}

// -----

// A chain also yielded at a second index that reaches the function return
// stays in the producer.
// CHECK-LABEL: func.func @keeps_chain_yielded_twice_with_return
// CHECK: %[[K1:.*]]:2 = distributed.DistributedKernel () <
// CHECK: distributed.DistributedKernel (%[[K1]]#0 : tensor<8xf32>)
// CHECK: return %{{.*}}, %[[K1]]#1
func.func @keeps_chain_yielded_twice_with_return() -> (tensor<8xf32>, tensor<8xf32>) {
  %k1:2 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
      -> (tensor<8xf32>, tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    %cst = stablehlo.constant dense<2.0> : tensor<8xf32>
    %e = stablehlo.exponential %cst : tensor<8xf32>
    distributed.DistributedYield (%e : tensor<8xf32>, %e : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1#0 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>):
    %m = stablehlo.multiply %b, %b : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  return %k2, %k1#1 : tensor<8xf32>, tensor<8xf32>
}

// -----

// Two chains sharing a subexpression, both yielded to one consumer, move
// together.
// CHECK-LABEL: func.func @sinks_chains_sharing_subexpression
// CHECK-NOT: distributed.DistributedKernel
// CHECK: distributed.DistributedKernel () <
// CHECK: stablehlo.constant
// CHECK: stablehlo.exponential
// CHECK: stablehlo.negate
// CHECK-NOT: distributed.DistributedKernel
func.func @sinks_chains_sharing_subexpression() -> tensor<8xf32> {
  %k1:2 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
      -> (tensor<8xf32>, tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    %cst = stablehlo.constant dense<2.0> : tensor<8xf32>
    %e = stablehlo.exponential %cst : tensor<8xf32>
    %n = stablehlo.negate %cst : tensor<8xf32>
    distributed.DistributedYield (%e : tensor<8xf32>, %n : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1#0 : tensor<8xf32>, %k1#1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>, %c: tensor<8xf32>):
    %m = stablehlo.multiply %b, %c : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  return %k2 : tensor<8xf32>
}

// -----

// A producer with a side effect survives after its chain sinks.
// CHECK-LABEL: func.func @keeps_effectful_producer
// CHECK: distributed.DistributedKernel () <
// CHECK: stablehlo.custom_call @side_effect
// CHECK: distributed.DistributedKernel () <
// CHECK: stablehlo.multiply
func.func @keeps_effectful_producer() -> tensor<8xf32> {
  %k1 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    %cst = stablehlo.constant dense<2.0> : tensor<8xf32>
    %other = stablehlo.constant dense<3.0> : tensor<8xf32>
    %fx = stablehlo.custom_call @side_effect(%other) {has_side_effect = true} : (tensor<8xf32>) -> tensor<8xf32>
    distributed.DistributedYield (%cst : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>):
    %m = stablehlo.multiply %b, %b : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  return %k2 : tensor<8xf32>
}

// -----

// A kernel taking the same value twice gets one copy of the chain.
// CHECK-LABEL: func.func @sinks_value_taken_twice
// CHECK-NOT: distributed.DistributedKernel
// CHECK: distributed.DistributedKernel () <
// CHECK: %[[CST:.*]] = stablehlo.constant
// CHECK-NEXT: stablehlo.multiply %[[CST]], %[[CST]]
// CHECK-NOT: stablehlo.constant
func.func @sinks_value_taken_twice() -> tensor<8xf32> {
  %k1 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    %cst = stablehlo.constant dense<2.0> : tensor<8xf32>
    distributed.DistributedYield (%cst : tensor<8xf32>)
  }
  %k2 = distributed.DistributedKernel (%k1 : tensor<8xf32>, %k1 : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%b: tensor<8xf32>, %c: tensor<8xf32>):
    %m = stablehlo.multiply %b, %c : tensor<8xf32>
    distributed.DistributedYield (%m : tensor<8xf32>)
  }
  return %k2 : tensor<8xf32>
}
