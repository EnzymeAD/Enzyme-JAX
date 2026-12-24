// RUN: enzymexlamlir-opt %s --auto-batching --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=lu_slice_to_batch;concat_insert_dim_lu" --transform-interpreter --enzyme-hlo-remove-transform --canonicalize | FileCheck %s --check-prefix=TD

module {
  // Single used result (`output`) lifted out of a constant-trip while loop.
  func.func @while_lu_single_result(%A: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %init = stablehlo.constant dense<0.0> : tensor<4x2x2xf64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i64>, tensor<4x2x2xf64>
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %As = stablehlo.dynamic_slice %A, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xf64>
      %Ar = stablehlo.reshape %As : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
      %out, %piv, %perm, %info = enzymexla.linalg.lu %Ar : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
      %or = stablehlo.reshape %out : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
      %acc1 = stablehlo.dynamic_update_slice %acc, %or, %i, %c0, %c0 : (tensor<4x2x2xf64>, tensor<1x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<4x2x2xf64>
    }
    return %r#1 : tensor<4x2x2xf64>
  }

  // All four results (including distinct pivot/perm sizes and scalar `info`)
  // lifted out of a constant-trip while loop.
  func.func @while_lu_all_results(%A: tensor<4x3x2xf64>) -> (tensor<4x3x2xf64>, tensor<4x2xi32>, tensor<4x3xi32>, tensor<4xi32>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %z0 = stablehlo.constant dense<0.0> : tensor<4x3x2xf64>
    %z1 = stablehlo.constant dense<0> : tensor<4x2xi32>
    %z2 = stablehlo.constant dense<0> : tensor<4x3xi32>
    %z3 = stablehlo.constant dense<0> : tensor<4xi32>
    %r:5 = stablehlo.while(%i = %c0, %a0 = %z0, %a1 = %z1, %a2 = %z2, %a3 = %z3) : tensor<i64>, tensor<4x3x2xf64>, tensor<4x2xi32>, tensor<4x3xi32>, tensor<4xi32>
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %As = stablehlo.dynamic_slice %A, %i, %c0, %c0, sizes = [1, 3, 2] : (tensor<4x3x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x3x2xf64>
      %Ar = stablehlo.reshape %As : (tensor<1x3x2xf64>) -> tensor<3x2xf64>
      %out, %piv, %perm, %info = enzymexla.linalg.lu %Ar : (tensor<3x2xf64>) -> (tensor<3x2xf64>, tensor<2xi32>, tensor<3xi32>, tensor<i32>)
      %or = stablehlo.reshape %out : (tensor<3x2xf64>) -> tensor<1x3x2xf64>
      %pr = stablehlo.reshape %piv : (tensor<2xi32>) -> tensor<1x2xi32>
      %mr = stablehlo.reshape %perm : (tensor<3xi32>) -> tensor<1x3xi32>
      %ir = stablehlo.reshape %info : (tensor<i32>) -> tensor<1xi32>
      %n0 = stablehlo.dynamic_update_slice %a0, %or, %i, %c0, %c0 : (tensor<4x3x2xf64>, tensor<1x3x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x3x2xf64>
      %n1 = stablehlo.dynamic_update_slice %a1, %pr, %i, %c0 : (tensor<4x2xi32>, tensor<1x2xi32>, tensor<i64>, tensor<i64>) -> tensor<4x2xi32>
      %n2 = stablehlo.dynamic_update_slice %a2, %mr, %i, %c0 : (tensor<4x3xi32>, tensor<1x3xi32>, tensor<i64>, tensor<i64>) -> tensor<4x3xi32>
      %n3 = stablehlo.dynamic_update_slice %a3, %ir, %i : (tensor<4xi32>, tensor<1xi32>, tensor<i64>) -> tensor<4xi32>
      stablehlo.return %i1, %n0, %n1, %n2, %n3 : tensor<i64>, tensor<4x3x2xf64>, tensor<4x2xi32>, tensor<4x3xi32>, tensor<4xi32>
    }
    return %r#1, %r#2, %r#3, %r#4 : tensor<4x3x2xf64>, tensor<4x2xi32>, tensor<4x3xi32>, tensor<4xi32>
  }

  // Parallel while loop (`ParallelWhileToBatchedScatter`).
  func.func @parallel_while_lu(%A: tensor<4x2x2xf64>, %out_init: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %out_init) : tensor<i64>, tensor<4x2x2xf64> attributes {enzymexla.parallel}
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %As = stablehlo.dynamic_slice %A, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xf64>
      %Ar = stablehlo.reshape %As : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
      %out, %piv, %perm, %info = enzymexla.linalg.lu %Ar : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
      %or = stablehlo.reshape %out : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
      %acc1 = stablehlo.dynamic_update_slice %acc, %or, %i, %c0, %c0 : (tensor<4x2x2xf64>, tensor<1x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<4x2x2xf64>
    }
    return %r#1 : tensor<4x2x2xf64>
  }

  // `SliceToBatch` preserving multiple results (including scalar `info`).
  func.func @slice_to_batch_lu(%A: tensor<2x2x2xf64>) -> (tensor<2x2xf64>, tensor<i32>, tensor<2x2xf64>, tensor<i32>) {
    %s0 = stablehlo.slice %A [0:1, 0:2, 0:2] : (tensor<2x2x2xf64>) -> tensor<1x2x2xf64>
    %s1 = stablehlo.slice %A [1:2, 0:2, 0:2] : (tensor<2x2x2xf64>) -> tensor<1x2x2xf64>
    %r0 = stablehlo.reshape %s0 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %r1 = stablehlo.reshape %s1 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %o0, %p0, %m0, %i0 = enzymexla.linalg.lu %r0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %o1, %p1, %m1, %i1 = enzymexla.linalg.lu %r1 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    return %o0, %i0, %o1, %i1 : tensor<2x2xf64>, tensor<i32>, tensor<2x2xf64>, tensor<i32>
  }

  // `ConcatInsertDimToBatch` when only one result is used (same index, including
  // non-zero index and scalar `info`).
  func.func @concat_lu_info(%a0: tensor<2x2xf64>, %a1: tensor<2x2xf64>) -> tensor<2xi32> {
    %o0, %p0, %m0, %i0 = enzymexla.linalg.lu %a0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %o1, %p1, %m1, %i1 = enzymexla.linalg.lu %a1 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %r0 = stablehlo.reshape %i0 : (tensor<i32>) -> tensor<1xi32>
    %r1 = stablehlo.reshape %i1 : (tensor<i32>) -> tensor<1xi32>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
    return %c : tensor<2xi32>
  }

  // `ConcatInsertDimToBatch` with an extra size-1 insertion dim on `output`.
  func.func @concat_lu_extra_unit_dim(%a0: tensor<2x2xf64>, %a1: tensor<2x2xf64>) -> tensor<2x1x2x2xf64> {
    %o0, %p0, %m0, %i0 = enzymexla.linalg.lu %a0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %o1, %p1, %m1, %i1 = enzymexla.linalg.lu %a1 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %r0 = stablehlo.reshape %o0 : (tensor<2x2xf64>) -> tensor<1x1x2x2xf64>
    %r1 = stablehlo.reshape %o1 : (tensor<2x2xf64>) -> tensor<1x1x2x2xf64>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1x1x2x2xf64>, tensor<1x1x2x2xf64>) -> tensor<2x1x2x2xf64>
    return %c : tensor<2x1x2x2xf64>
  }

  // Negative test: different result indices (`pivots` vs `permutation`) have
  // the same type `tensor<2xi32>` and must not be batched together.
  func.func @concat_lu_mismatched_result_idx(%a0: tensor<2x2xf64>, %a1: tensor<2x2xf64>) -> tensor<2x2xi32> {
    %o0, %p0, %m0, %i0 = enzymexla.linalg.lu %a0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %o1, %p1, %m1, %i1 = enzymexla.linalg.lu %a1 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %r0 = stablehlo.reshape %p0 : (tensor<2xi32>) -> tensor<1x2xi32>
    %r1 = stablehlo.reshape %m1 : (tensor<2xi32>) -> tensor<1x2xi32>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1x2xi32>, tensor<1x2xi32>) -> tensor<2x2xi32>
    return %c : tensor<2x2xi32>
  }

  // Negative test: another result (`pivots`) is still used outside the concat.
  func.func @concat_lu_other_result_used(%a0: tensor<2x2xf64>, %a1: tensor<2x2xf64>) -> (tensor<2x2x2xf64>, tensor<2xi32>) {
    %o0, %p0, %m0, %i0 = enzymexla.linalg.lu %a0 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %o1, %p1, %m1, %i1 = enzymexla.linalg.lu %a1 : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
    %r0 = stablehlo.reshape %o0 : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
    %r1 = stablehlo.reshape %o1 : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1x2x2xf64>, tensor<1x2x2xf64>) -> tensor<2x2x2xf64>
    return %c, %p0 : tensor<2x2x2xf64>, tensor<2xi32>
  }

  // Negative test: dynamic input shapes may differ at runtime (and multiple
  // dynamic dims are unsupported by `ReshapeOpCreate`) even when `info` is
  // static.
  func.func @concat_lu_dynamic(%a0: tensor<?x?xf64>, %a1: tensor<?x?xf64>) -> tensor<2xi32> {
    %o0, %p0, %m0, %i0 = enzymexla.linalg.lu %a0 : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>)
    %o1, %p1, %m1, %i1 = enzymexla.linalg.lu %a1 : (tensor<?x?xf64>) -> (tensor<?x?xf64>, tensor<?xi32>, tensor<?xi32>, tensor<i32>)
    %r0 = stablehlo.reshape %i0 : (tensor<i32>) -> tensor<1xi32>
    %r1 = stablehlo.reshape %i1 : (tensor<i32>) -> tensor<1xi32>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
    return %c : tensor<2xi32>
  }
}

// CHECK-LABEL: func.func @while_lu_single_result(%arg0: tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[OUT:.*]], %{{.*}}, %{{.*}}, %{{.*}} = enzymexla.linalg.lu %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK-NOT:     stablehlo.while
// CHECK-NOT:     enzymexla.linalg.lu

// CHECK-LABEL: func.func @while_lu_all_results(%arg0: tensor<4x3x2xf64>) -> (tensor<4x3x2xf64>, tensor<4x2xi32>, tensor<4x3xi32>, tensor<4xi32>)
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[OUT:.*]], %[[PIV:.*]], %[[PERM:.*]], %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<4x3x2xf64>) -> (tensor<4x3x2xf64>, tensor<4x2xi32>, tensor<4x3xi32>, tensor<4xi32>)
// CHECK-NOT:     stablehlo.while
// CHECK-NOT:     enzymexla.linalg.lu

// CHECK-LABEL: func.func @parallel_while_lu(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NOT:     stablehlo.while
// CHECK:         enzymexla.linalg.lu %{{.*}} : (tensor<4x2x2xf64>) -> (tensor<4x2x2xf64>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4xi32>)
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.while

// TD-LABEL: func.func @slice_to_batch_lu(%arg0: tensor<2x2x2xf64>)
// TD-NEXT:    %[[OUT:.*]], %{{.*}}, %{{.*}}, %[[INFO:.*]] = enzymexla.linalg.lu %arg0 : (tensor<2x2x2xf64>) -> (tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>)
// TD-NOT:     enzymexla.linalg.lu

// TD-LABEL: func.func @concat_lu_info(%arg0: tensor<2x2xf64>, %arg1: tensor<2x2xf64>) -> tensor<2xi32>
// TD:         %[[CAT:.*]] = stablehlo.concatenate {{.*}} dim = 0 : (tensor<1x2x2xf64>, tensor<1x2x2xf64>) -> tensor<2x2x2xf64>
// TD-NEXT:    %{{.*}}, %{{.*}}, %{{.*}}, %[[INFO:.*]] = enzymexla.linalg.lu %[[CAT]] : (tensor<2x2x2xf64>) -> (tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>)
// TD-NEXT:    %[[T:.*]] = stablehlo.transpose %[[INFO]], dims = [0] : (tensor<2xi32>) -> tensor<2xi32>
// TD-NOT:     enzymexla.linalg.lu
// TD-NEXT:    return %[[T]] : tensor<2xi32>

// TD-LABEL: func.func @concat_lu_extra_unit_dim(%arg0: tensor<2x2xf64>, %arg1: tensor<2x2xf64>) -> tensor<2x1x2x2xf64>
// TD:         %[[CAT:.*]] = stablehlo.concatenate {{.*}} dim = 0 : (tensor<1x2x2xf64>, tensor<1x2x2xf64>) -> tensor<2x2x2xf64>
// TD-NEXT:    %[[OUT:.*]], %{{.*}}, %{{.*}}, %{{.*}} = enzymexla.linalg.lu %[[CAT]] : (tensor<2x2x2xf64>) -> (tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>)
// TD-NEXT:    %[[RES:.*]] = stablehlo.reshape %[[OUT]] : (tensor<2x2x2xf64>) -> tensor<2x1x2x2xf64>
// TD-NEXT:    %[[T:.*]] = stablehlo.transpose %[[RES]], dims = [0, 1, 2, 3] : (tensor<2x1x2x2xf64>) -> tensor<2x1x2x2xf64>
// TD-NOT:     enzymexla.linalg.lu
// TD-NEXT:    return %[[T]] : tensor<2x1x2x2xf64>

// TD-LABEL: func.func @concat_lu_mismatched_result_idx(
// TD:         enzymexla.linalg.lu %arg0 : (tensor<2x2xf64>)
// TD:         enzymexla.linalg.lu %arg1 : (tensor<2x2xf64>)

// TD-LABEL: func.func @concat_lu_other_result_used(
// TD:         enzymexla.linalg.lu %arg0 : (tensor<2x2xf64>)
// TD:         enzymexla.linalg.lu %arg1 : (tensor<2x2xf64>)

// TD-LABEL: func.func @concat_lu_dynamic(
// TD:         enzymexla.linalg.lu %arg0 : (tensor<?x?xf64>)
// TD:         enzymexla.linalg.lu %arg1 : (tensor<?x?xf64>)
