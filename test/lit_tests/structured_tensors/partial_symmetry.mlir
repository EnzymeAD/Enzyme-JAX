// RUN: enzymexlamlir-opt --partial-symmetry-annotate --enzyme-hlo-generate-td="patterns=transpose_partial_symmetry_simplify" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

func.func @test_constant() -> tensor<2x2xf32> {
  %cst = stablehlo.constant dense<[[1.0, 2.0], [2.0, 3.0]]> : tensor<2x2xf32>
  %0 = stablehlo.transpose %cst, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}
// CHECK: func.func @test_constant() -> tensor<2x2xf32> {
// CHECK-NEXT: %cst = stablehlo.constant {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} dense<{{.*}}> : tensor<2x2xf32>
// CHECK-NEXT: return %cst : tensor<2x2xf32>
// CHECK-NEXT: }

func.func @test_propagate() -> tensor<2x2x2x3xf32> {
  %cst0 = stablehlo.constant dense<[[[1.0, 2.0], [3.0, 4.0]], [[3.0, 4.0], [5.0, 6.0]]]> : tensor<2x2x2xf32>
  %cst1 = stablehlo.constant dense<[[[1.0, 2.0], [2.0, 3.0]], [[2.0, 3.0], [3.0, 4.0]]]> : tensor<2x2x2xf32>
  %0 = stablehlo.add %cst0, %cst1 : tensor<2x2x2xf32>
  %1 = stablehlo.transpose %0, dims = [0, 2, 1] : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
  %2 = stablehlo.broadcast_in_dim %1, dims = [1, 0, 2] : (tensor<2x2x2xf32>) -> tensor<2x2x2x3xf32>
  %3 = stablehlo.transpose %2, dims = [0, 2, 1, 3] : (tensor<2x2x2x3xf32>) -> tensor<2x2x2x3xf32>
  return %3 : tensor<2x2x2x3xf32>
}
// CHECK: func.func @test_propagate() -> tensor<2x2x2x3xf32> {
// CHECK-NEXT: %cst = stablehlo.constant {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} dense<{{.*}}> : tensor<2x2x2xf32>
// CHECK-NEXT: %cst_0 = stablehlo.constant {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1, 2]>>]} dense<{{.*}}> : tensor<2x2x2xf32>
// CHECK-NEXT: %0 = stablehlo.add %cst, %cst_0 {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : tensor<2x2x2xf32>
// CHECK-NEXT: %1 = stablehlo.transpose %0, dims = [0, 2, 1] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 2]>>]} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
// CHECK-NEXT: %2 = stablehlo.broadcast_in_dim %1, dims = [1, 0, 2] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[1, 2]>>]} : (tensor<2x2x2xf32>) -> tensor<2x2x2x3xf32>
// CHECK-NEXT: return %2 : tensor<2x2x2x3xf32>
// CHECK-NEXT: }

func.func @test_add_generate_symmetry(%arg0: tensor<3x2x3xf32>) -> tensor<3x2x3xf32> {
  %0 = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<3x2x3xf32>) -> tensor<3x2x3xf32>
  %1 = stablehlo.add %0, %arg0 : tensor<3x2x3xf32>
  return %1 : tensor<3x2x3xf32>
}
// CHECK: func.func @test_add_generate_symmetry(%arg0: tensor<3x2x3xf32>) -> tensor<3x2x3xf32> {
// CHECK-NEXT: %0 = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<3x2x3xf32>) -> tensor<3x2x3xf32>
// CHECK-NEXT: %1 = stablehlo.add %0, %arg0 {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 2]>>]} : tensor<3x2x3xf32>
// CHECK-NEXT: return %1 : tensor<3x2x3xf32>
// CHECK-NEXT: }

func.func @test_dot_general_propagate(%arg0: tensor<2x2x3xf32> {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]}) -> tensor<2x2x2x2xf32> { 
  %cst1 = stablehlo.constant dense<[[[1.0, 2.0], [2.0, 3.0]], [[2.0, 3.0], [3.0, 4.0]], [[2.0, 3.0], [3.0, 4.0]]]> : tensor<3x2x2xf32>
  %0 = stablehlo.dot_general %arg0, %cst1, batching_dims = [0, 1] x [1, 2], contracting_dims = [2] x [0] : (tensor<2x2x3xf32>, tensor<3x2x2xf32>) -> tensor<2x2xf32>
  %1 = stablehlo.dot_general %0, %0, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %tmp = stablehlo.broadcast_in_dim %1, dims = [0, 1] : (tensor<2x2xf32>) -> tensor<2x2x3xf32>
  %2 = stablehlo.dot_general %arg0, %tmp, contracting_dims = [2] x [2] : (tensor<2x2x3xf32>, tensor<2x2x3xf32>) -> tensor<2x2x2x2xf32> 
  return %2 : tensor<2x2x2x2xf32>
}
// CHECK: func.func @test_dot_general_propagate(%arg0: tensor<2x2x3xf32> {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]}) -> tensor<2x2x2x2xf32> {
// CHECK-NEXT: %cst = stablehlo.constant {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[1, 2]>>]} dense<{{.*}}> : tensor<3x2x2xf32>
// CHECK-NEXT: %0 = stablehlo.dot_general %arg0, %cst, batching_dims = [0, 1] x [1, 2], contracting_dims = [2] x [0] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : (tensor<2x2x3xf32>, tensor<3x2x2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %1 = stablehlo.dot_general %0, %0, contracting_dims = [1] x [0] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %2 = stablehlo.broadcast_in_dim %1, dims = [0, 1] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : (tensor<2x2xf32>) -> tensor<2x2x3xf32>
// CHECK-NEXT: %3 = stablehlo.dot_general %arg0, %2, contracting_dims = [2] x [2] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>, <[2, 3]>>]} : (tensor<2x2x3xf32>, tensor<2x2x3xf32>) -> tensor<2x2x2x2xf32>
// CHECK-NEXT: return %3 : tensor<2x2x2x2xf32>
// CHECK-NEXT: }

func.func @test_dot_general_generate_symmetry(%arg0: tensor<3x3x3xf32>) -> tensor<3x3x3xf32> {
  %0 = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  %1 = stablehlo.dot_general %arg0, %0, batching_dims = [1] x [1], contracting_dims = [0] x [2] : (tensor<3x3x3xf32>, tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  return %1 : tensor<3x3x3xf32>
}
// CHECK: func.func @test_dot_general_generate_symmetry(%arg0: tensor<3x3x3xf32>) -> tensor<3x3x3xf32> {
// CHECK-NEXT: %0 = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
// CHECK-NEXT: %1 = stablehlo.dot_general %arg0, %0, batching_dims = [1] x [1], contracting_dims = [0] x [2] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[1, 2]>>]} : (tensor<3x3x3xf32>, tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
// CHECK-NEXT: return %1 : tensor<3x3x3xf32>
// CHECK-NEXT: }

func.func @test_scalar_multiply(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %cst = stablehlo.constant dense<9.900000e-01> : tensor<f32>
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %1 = stablehlo.add %0, %arg0 : tensor<2x2xf32>
  %2 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
  %3 = stablehlo.multiply %1, %2 : tensor<2x2xf32>
  return %3 : tensor<2x2xf32>
}
// CHECK: func.func @test_scalar_multiply(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> {
// CHECK-NEXT: %cst = stablehlo.constant dense<9.900000e-01> : tensor<f32>
// CHECK-NEXT: %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %1 = stablehlo.add %0, %arg0 {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : tensor<2x2xf32>
// CHECK-NEXT: %2 = stablehlo.broadcast_in_dim %cst, dims = [] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : (tensor<f32>) -> tensor<2x2xf32>
// CHECK-NEXT: %3 = stablehlo.multiply %1, %2 {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : tensor<2x2xf32>
// CHECK-NEXT: return %3 : tensor<2x2xf32>
// CHECK-NEXT: }

// CHECK-LABEL: func.func @test_non_entry_block_arg_no_crash
func.func @test_non_entry_block_arg_no_crash(
    %arg0: tensor<2x2xf32> {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]},
    %arg1: tensor<2x2xf32>,
    %cond: i1) -> (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) {
  cf.cond_br %cond, ^bb1(%arg0, %arg1, %arg0, %arg1 : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>), ^bb1(%arg1, %arg0, %arg1, %arg0 : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>)
// CHECK: ^{{.+}}(%[[B0:.+]]: tensor<2x2xf32>, %[[B1:.+]]: tensor<2x2xf32>, %[[B2:.+]]: tensor<2x2xf32>, %[[B3:.+]]: tensor<2x2xf32>):
^bb1(%b0: tensor<2x2xf32>, %b1: tensor<2x2xf32>, %b2: tensor<2x2xf32>, %b3: tensor<2x2xf32>):
  // CHECK-NEXT: %[[T0:.+]] = stablehlo.transpose %[[B0]], dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: %[[T0_2:.+]] = stablehlo.transpose %[[T0]], dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: %[[T3:.+]] = stablehlo.transpose %[[B3]], dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[B1]], %[[B2]], %[[T0_2]], %[[T3]]
  %0 = stablehlo.transpose %b0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %2 = stablehlo.transpose %b3, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %b1, %b2, %1, %2 : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>
}

// CHECK-LABEL: func.func @test_non_entry_block_arg_all_symmetric
func.func @test_non_entry_block_arg_all_symmetric(
    %arg0: tensor<2x2xf32> {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]},
    %cond: i1) -> tensor<2x2xf32> {
  %cst = stablehlo.constant dense<[[1.0, 2.0], [2.0, 3.0]]> : tensor<2x2xf32>
  cf.cond_br %cond, ^bb1(%arg0 : tensor<2x2xf32>), ^bb1(%cst : tensor<2x2xf32>)
// CHECK: ^{{.+}}(%[[B0:.+]]: tensor<2x2xf32>):
^bb1(%b0: tensor<2x2xf32>):
  // CHECK-NEXT: %[[ADD:.+]] = stablehlo.add %[[B0]], %[[B0]] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} : tensor<2x2xf32>
  // CHECK-NEXT: return %[[ADD]] : tensor<2x2xf32>
  %0 = stablehlo.add %b0, %b0 : tensor<2x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %1 : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @test_scf_if_multi_result
func.func @test_scf_if_multi_result(
    %arg0: tensor<2x2xf32>,
    %arg1: tensor<2x2xf32> {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]},
    %cond: i1) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  // CHECK: %[[IF:.+]]:2 = scf.if %arg2 -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  // CHECK: } {enzymexla.partial_symmetry = {{\[}}[], #enzymexla.partial_symmetry<<[0, 1]>>]}
  // CHECK-NEXT: %[[T0:.+]] = stablehlo.transpose %[[IF]]#0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[T0]], %[[IF]]#1 : tensor<2x2xf32>, tensor<2x2xf32>
  %0:2 = scf.if %cond -> (tensor<2x2xf32>, tensor<2x2xf32>) {
    scf.yield %arg0, %arg1 : tensor<2x2xf32>, tensor<2x2xf32>
  } else {
    scf.yield %arg1, %arg1 : tensor<2x2xf32>, tensor<2x2xf32>
  }
  %t0 = stablehlo.transpose %0#0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %t1 = stablehlo.transpose %0#1, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %t0, %t1 : tensor<2x2xf32>, tensor<2x2xf32>
}

// CHECK-LABEL: func.func @test_unhandled_op_not_symmetric
func.func @test_unhandled_op_not_symmetric(
    %arg0: tensor<2x2xf32>,
    %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
  // CHECK-NEXT: %[[SUB:.+]] = stablehlo.subtract %arg0, %arg1 : tensor<2x2xf32>
  // CHECK-NEXT: %[[T:.+]] = stablehlo.transpose %[[SUB]], dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[T]] : tensor<2x2xf32>
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<2x2xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %1 : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @test_nonsquare_broadcast
func.func @test_nonsquare_broadcast(%arg0: tensor<f32>) -> tensor<3x2xf32> {
  // CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
  // CHECK-NEXT: %[[T:.+]] = stablehlo.transpose %[[B]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  // CHECK-NEXT: return %[[T]] : tensor<3x2xf32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %1 : tensor<3x2xf32>
}

// CHECK-LABEL: func.func @test_broadcast_matching_static_dims
func.func @test_broadcast_matching_static_dims(%arg0: tensor<f32>) -> tensor<2x3x2xf32> {
  // CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %arg0, dims = [] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 2]>>]} : (tensor<f32>) -> tensor<2x3x2xf32>
  // CHECK-NEXT: return %[[B]] : tensor<2x3x2xf32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) -> tensor<2x3x2xf32>
  %1 = stablehlo.transpose %0, dims = [2, 1, 0] : (tensor<2x3x2xf32>) -> tensor<2x3x2xf32>
  return %1 : tensor<2x3x2xf32>
}

// CHECK-LABEL: func.func @test_broadcast_stretched_unit_dims
func.func @test_broadcast_stretched_unit_dims() -> tensor<3x2xf32> {
  // CHECK-NEXT: %[[C:.+]] = stablehlo.constant {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>]} dense<1.000000e+00> : tensor<1x1xf32>
  // CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0, 1] : (tensor<1x1xf32>) -> tensor<2x3xf32>
  // CHECK-NEXT: %[[T:.+]] = stablehlo.transpose %[[B]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  // CHECK-NEXT: return %[[T]] : tensor<3x2xf32>
  %cst = stablehlo.constant dense<[[1.0]]> : tensor<1x1xf32>
  %0 = stablehlo.broadcast_in_dim %cst, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<2x3xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %1 : tensor<3x2xf32>
}

// CHECK-LABEL: func.func @test_transpose_incompatible_sharding
func.func @test_transpose_incompatible_sharding(
    %arg0: tensor<2x2xf32> {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>], mhlo.sharding = "{replicated}"}) -> tensor<2x2xf32> {
  // CHECK-NEXT: %[[T:.+]] = stablehlo.transpose %arg0, dims = [1, 0] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[0, 1]>>], mhlo.sharding = "{devices=[2,1]<=[2]}"} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[T]] : tensor<2x2xf32>
  %0 = stablehlo.transpose %arg0, dims = [1, 0] {mhlo.sharding = "{devices=[2,1]<=[2]}"} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @test_dot_general_non_involution_symmetric
func.func @test_dot_general_non_involution_symmetric(%arg0: tensor<2x3x4xf32>) -> tensor<2x4x4xf32> {
  // CHECK-NEXT: %[[R:.+]] = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  // CHECK-NEXT: %[[D:.+]] = stablehlo.dot_general %arg0, %[[R]], batching_dims = [0] x [2], contracting_dims = [1] x [0] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[1, 2]>>]} : (tensor<2x3x4xf32>, tensor<3x4x2xf32>) -> tensor<2x4x4xf32>
  // CHECK-NEXT: return %[[D]] : tensor<2x4x4xf32>
  %rhs = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %dot = stablehlo.dot_general %arg0, %rhs, batching_dims = [0] x [2], contracting_dims = [1] x [0] : (tensor<2x3x4xf32>, tensor<3x4x2xf32>) -> tensor<2x4x4xf32>
  return %dot : tensor<2x4x4xf32>
}

// CHECK-LABEL: func.func @test_dot_general_non_involution_not_symmetric
func.func @test_dot_general_non_involution_not_symmetric(%arg0: tensor<3x3x3xf32>) -> tensor<3x3x3xf32> {
  // CHECK-NEXT: %[[R:.+]] = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  // CHECK-NEXT: %[[D:.+]] = stablehlo.dot_general %arg0, %[[R]], batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<3x3x3xf32>, tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  // CHECK-NEXT: return %[[D]] : tensor<3x3x3xf32>
  %rhs = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  %dot = stablehlo.dot_general %arg0, %rhs, batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<3x3x3xf32>, tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  return %dot : tensor<3x3x3xf32>
}

// CHECK-LABEL: func.func @test_dot_general_lhs_non_involution_symmetric
func.func @test_dot_general_lhs_non_involution_symmetric(%arg0: tensor<2x3x4xf32>) -> tensor<2x4x4xf32> {
  // CHECK-NEXT: %[[L:.+]] = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  // CHECK-NEXT: %[[D:.+]] = stablehlo.dot_general %[[L]], %arg0, batching_dims = [2] x [0], contracting_dims = [0] x [1] {enzymexla.partial_symmetry = [#enzymexla.partial_symmetry<<[1, 2]>>]} : (tensor<3x4x2xf32>, tensor<2x3x4xf32>) -> tensor<2x4x4xf32>
  // CHECK-NEXT: return %[[D]] : tensor<2x4x4xf32>
  %lhs = stablehlo.transpose %arg0, dims = [1, 2, 0] : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  %dot = stablehlo.dot_general %lhs, %arg0, batching_dims = [2] x [0], contracting_dims = [0] x [1] : (tensor<3x4x2xf32>, tensor<2x3x4xf32>) -> tensor<2x4x4xf32>
  return %dot : tensor<2x4x4xf32>
}

// CHECK-LABEL: func.func @test_dot_general_3cycle_contraction_not_symmetric
func.func @test_dot_general_3cycle_contraction_not_symmetric(%arg0: tensor<2x2x2x3xf32>) -> tensor<3x3xf32> {
  // CHECK-NEXT: %[[D:.+]] = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0, 1, 2] x [1, 2, 0] : (tensor<2x2x2x3xf32>, tensor<2x2x2x3xf32>) -> tensor<3x3xf32>
  // CHECK-NEXT: return %[[D]] : tensor<3x3xf32>
  %dot = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0, 1, 2] x [1, 2, 0] : (tensor<2x2x2x3xf32>, tensor<2x2x2x3xf32>) -> tensor<3x3xf32>
  return %dot : tensor<3x3xf32>
}
