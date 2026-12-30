// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Shifted iota chains fold to depth <= 1 (cancelling back to bare iota or
// combining into a single subtract).
sdy.mesh @mesh = <["x"=2]>
func.func @fold_shifted_iota(
    %a: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xi32>, tensor<16xi32>) {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<2> : tensor<16xi32>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %shifted = stablehlo.subtract %iota, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %s0 = stablehlo.slice %shifted [3:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<13xi32>
  %s1 = stablehlo.slice %shifted [4:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<12xi32>
  %d0 = stablehlo.dynamic_update_slice %a, %s0, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<13xi32>, tensor<i32>) -> tensor<16xi32>
  %d1 = stablehlo.dynamic_update_slice %b, %s1, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<12xi32>, tensor<i32>) -> tensor<16xi32>
  return %d0, %d1 : tensor<16xi32>, tensor<16xi32>
}

// CHECK-LABEL: func.func @fold_shifted_iota
// CHECK-DAG: %[[M1:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<-1> : tensor<16xi32>
// CHECK-DAG: %[[I0:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
// CHECK-DAG: %[[FOLDED:.+]] = stablehlo.subtract %{{.+}}, %[[M1]]
// CHECK-NOT: stablehlo.subtract
// CHECK: stablehlo.dynamic_update_slice %arg0
// CHECK: stablehlo.dynamic_update_slice %arg1

// -----

// Commutative add with an sdy.constant splat on the LHS also folds.
sdy.mesh @mesh = <["x"=2]>
func.func @fold_add_lhs_sdy_constant(
    %a: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xi32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<3> : tensor<16xi32>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %shifted = stablehlo.add %c3, %iota {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
  %s = stablehlo.slice %shifted [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>) -> tensor<13xi32>
  %d = stablehlo.dynamic_update_slice %a, %s, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xi32>, tensor<13xi32>, tensor<i32>) -> tensor<16xi32>
  return %d : tensor<16xi32>
}

// CHECK-LABEL: func.func @fold_add_lhs_sdy_constant
// CHECK-NOT: stablehlo.add
// CHECK-DAG: %[[M2:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<-2> : tensor<16xi32>
// CHECK-DAG: %[[IOTA:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi32>
// CHECK: %[[SUB:.+]] = stablehlo.subtract %[[IOTA]], %[[M2]]
// CHECK-NOT: stablehlo.subtract
// CHECK: %[[SL:.+]] = stablehlo.slice %[[SUB]] [1:14]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[SL]]
// CHECK: return %[[D]]

// -----

// The combined offset wraps around at the bit width of the element type: an
// i8 iota widened by 129 and shifted by -2 is the wide iota minus 127.
sdy.mesh @mesh = <["x"=2]>
func.func @fold_narrow_int_wraps(
    %a: tensor<400xi8> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<400xi8> {
  %c129 = stablehlo.constant dense<129> : tensor<i32>
  %c2 = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<2> : tensor<270xi8>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<270xi8>
  %shifted = stablehlo.add %iota, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<270xi8>
  %d = stablehlo.dynamic_update_slice %a, %shifted, %c129 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<400xi8>, tensor<270xi8>, tensor<i32>) -> tensor<400xi8>
  return %d : tensor<400xi8>
}

// CHECK-LABEL: func.func @fold_narrow_int_wraps
// CHECK-NOT: stablehlo.add
// CHECK-DAG: %[[C:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<127> : tensor<400xi8>
// CHECK-DAG: %[[IOTA:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<400xi8>
// CHECK: %[[SUB:.+]] = stablehlo.subtract %[[IOTA]], %[[C]]
// CHECK-NOT: stablehlo.subtract
// CHECK: %[[SL:.+]] = stablehlo.slice %[[SUB]] [129:399]
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[SL]]
// CHECK: return %[[D]]
