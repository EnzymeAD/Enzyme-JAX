// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt --split-input-file | FileCheck %s

// DynamicSliceOpCreate must not fold a negative constant start index into
// stablehlo.slice (which rejects negative start indices).
module {
  func.func @transpose_dynamic_slice_negative_start(%arg0: tensor<6x4xf64>) -> tensor<1x4xf64> {
    %t = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<6x4xf64>) -> tensor<4x6xf64>
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %cm1 = stablehlo.constant dense<-1> : tensor<i64>
    %0 = stablehlo.dynamic_slice %t, %c0, %cm1, sizes = [4, 1] : (tensor<4x6xf64>, tensor<i64>, tensor<i64>) -> tensor<4x1xf64>
    %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<4x1xf64>) -> tensor<1x4xf64>
    return %1 : tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @transpose_dynamic_slice_negative_start(
// CHECK: %[[CM1:.+]] = stablehlo.constant dense<-1> : tensor<i64>
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[DS:.+]] = stablehlo.dynamic_slice %arg0, %[[CM1]], %[[C0]], sizes = [1, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
// CHECK: return %[[DS]]

// -----

// A huge positive constant start index (INT64_MAX) must not overflow
// `constStartInt + size` into a negative limit and fold to stablehlo.slice.
module {
  func.func @transpose_dynamic_slice_int64_max(%arg0: tensor<6x4xf64>) -> tensor<1x4xf64> {
    %t = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<6x4xf64>) -> tensor<4x6xf64>
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %cmax = stablehlo.constant dense<9223372036854775807> : tensor<i64>
    %0 = stablehlo.dynamic_slice %t, %c0, %cmax, sizes = [4, 1] : (tensor<4x6xf64>, tensor<i64>, tensor<i64>) -> tensor<4x1xf64>
    %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<4x1xf64>) -> tensor<1x4xf64>
    return %1 : tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @transpose_dynamic_slice_int64_max(
// CHECK: %[[CMAX:.+]] = stablehlo.constant dense<9223372036854775807> : tensor<i64>
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[DS:.+]] = stablehlo.dynamic_slice %arg0, %[[CMAX]], %[[C0]], sizes = [1, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
// CHECK: return %[[DS]]

// -----

// An unsigned start index with its top bit set (200 : ui8) is in bounds on a
// 300-element axis and must fold to slice [200:201], not sign-extend to -56.
module {
  func.func @transpose_dynamic_slice_unsigned_inbounds(%arg0: tensor<300x4xf64>) -> tensor<1x4xf64> {
    %t = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<300x4xf64>) -> tensor<4x300xf64>
    %c0 = stablehlo.constant dense<0> : tensor<ui8>
    %c200 = stablehlo.constant dense<200> : tensor<ui8>
    %0 = stablehlo.dynamic_slice %t, %c0, %c200, sizes = [4, 1] : (tensor<4x300xf64>, tensor<ui8>, tensor<ui8>) -> tensor<4x1xf64>
    %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<4x1xf64>) -> tensor<1x4xf64>
    return %1 : tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @transpose_dynamic_slice_unsigned_inbounds(
// CHECK: %[[SL:.+]] = stablehlo.slice %arg0 [200:201, 0:4] : (tensor<300x4xf64>) -> tensor<1x4xf64>
// CHECK: return %[[SL]]

// -----

// Standalone DynamicSliceToStatic must not overflow on INT64_MAX start index.
module {
  func.func @dynamic_slice_int64_max(%arg0: tensor<6x4xf64>) -> tensor<1x4xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %cmax = stablehlo.constant dense<9223372036854775807> : tensor<i64>
    %0 = stablehlo.dynamic_slice %arg0, %cmax, %c0, sizes = [1, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
    return %0 : tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @dynamic_slice_int64_max(
// CHECK: %[[CMAX:.+]] = stablehlo.constant dense<9223372036854775807> : tensor<i64>
// CHECK: %[[DS:.+]] = stablehlo.dynamic_slice %arg0, %[[CMAX]], %{{.+}}, sizes = [1, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
// CHECK: return %[[DS]]

// -----

// Standalone DynamicSliceToStatic must treat unsigned start indices as unsigned.
module {
  func.func @dynamic_slice_unsigned_inbounds(%arg0: tensor<300x4xf64>) -> tensor<1x4xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<ui8>
    %c200 = stablehlo.constant dense<200> : tensor<ui8>
    %0 = stablehlo.dynamic_slice %arg0, %c200, %c0, sizes = [1, 4] : (tensor<300x4xf64>, tensor<ui8>, tensor<ui8>) -> tensor<1x4xf64>
    return %0 : tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @dynamic_slice_unsigned_inbounds(
// CHECK: %[[SL:.+]] = stablehlo.slice %arg0 [200:201, 0:4] : (tensor<300x4xf64>) -> tensor<1x4xf64>
// CHECK: return %[[SL]]

// -----

// Unsigned out-of-bounds start indices (200 : ui8 on dim 100, and UINT64_MAX on
// dim 6) must remain dynamic_slice rather than wrapping or folding.
module {
  func.func @dynamic_slice_unsigned_oob(%arg0: tensor<100x4xf64>, %arg1: tensor<6x4xf64>) -> (tensor<1x4xf64>, tensor<1x4xf64>) {
    %c0_u8 = stablehlo.constant dense<0> : tensor<ui8>
    %c200_u8 = stablehlo.constant dense<200> : tensor<ui8>
    %0 = stablehlo.dynamic_slice %arg0, %c200_u8, %c0_u8, sizes = [1, 4] : (tensor<100x4xf64>, tensor<ui8>, tensor<ui8>) -> tensor<1x4xf64>
    %c0_u64 = stablehlo.constant dense<0> : tensor<ui64>
    %cmax_u64 = stablehlo.constant dense<18446744073709551615> : tensor<ui64>
    %1 = stablehlo.dynamic_slice %arg1, %cmax_u64, %c0_u64, sizes = [1, 4] : (tensor<6x4xf64>, tensor<ui64>, tensor<ui64>) -> tensor<1x4xf64>
    return %0, %1 : tensor<1x4xf64>, tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @dynamic_slice_unsigned_oob(
// CHECK: stablehlo.dynamic_slice %arg0,
// CHECK: stablehlo.dynamic_slice %arg1,

// -----

// INT64_MIN must remain dynamic_slice without crashing or folding.
module {
  func.func @dynamic_slice_int64_min(%arg0: tensor<6x4xf64>) -> tensor<1x4xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %cmin = stablehlo.constant dense<-9223372036854775808> : tensor<i64>
    %0 = stablehlo.dynamic_slice %arg0, %cmin, %c0, sizes = [1, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
    return %0 : tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @dynamic_slice_int64_min(
// CHECK: stablehlo.dynamic_slice %arg0,

// -----

// Exact upper boundaries: start=5, size=1 folds on dim 6; start=6, size=1 stays
// dynamic_slice; start=6, size=0 folds; dynamic dim stays dynamic_slice.
module {
  func.func @dynamic_slice_boundaries(%arg0: tensor<6x4xf64>, %arg1: tensor<?x4xf64>) -> (tensor<1x4xf64>, tensor<1x4xf64>, tensor<0x4xf64>, tensor<1x4xf64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c5 = stablehlo.constant dense<5> : tensor<i64>
    %c6 = stablehlo.constant dense<6> : tensor<i64>
    %0 = stablehlo.dynamic_slice %arg0, %c5, %c0, sizes = [1, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
    %1 = stablehlo.dynamic_slice %arg0, %c6, %c0, sizes = [1, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
    %2 = stablehlo.dynamic_slice %arg0, %c6, %c0, sizes = [0, 4] : (tensor<6x4xf64>, tensor<i64>, tensor<i64>) -> tensor<0x4xf64>
    %3 = stablehlo.dynamic_slice %arg1, %c0, %c0, sizes = [1, 4] : (tensor<?x4xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>
    return %0, %1, %2, %3 : tensor<1x4xf64>, tensor<1x4xf64>, tensor<0x4xf64>, tensor<1x4xf64>
  }
}

// CHECK-LABEL: func.func @dynamic_slice_boundaries(
// CHECK-DAG: %[[S2:.+]] = stablehlo.constant dense<> : tensor<0x4xf64>
// CHECK-DAG: %[[S0:.+]] = stablehlo.slice %arg0 [5:6, 0:4]
// CHECK-DAG: %[[S1:.+]] = stablehlo.dynamic_slice %arg0, %c{{.*}}, %c{{.*}}, sizes = [1, 4] : (tensor<6x4xf64>,
// CHECK-DAG: %[[S3:.+]] = stablehlo.dynamic_slice %arg1, %c{{.*}}, %c{{.*}}, sizes = [1, 4] : (tensor<?x4xf64>,
// CHECK: return %[[S0]], %[[S1]], %[[S2]], %[[S3]]
