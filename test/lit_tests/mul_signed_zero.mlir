// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s --check-prefixes=CHECK,CHECK-DEFAULT
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-hlo-opt{no_nan=true})" | FileCheck %s --check-prefixes=CHECK,CHECK-NONAN

module {
  // CHECK-LABEL: func.func @neg_zero_mul_signed_i64_convert
  // CHECK-SAME: (%[[ARG0:.*]]: tensor<i64>)
  // CHECK-DAG: %[[NZERO:.*]] = stablehlo.constant{{.*}} dense<-0.000000e+00> : tensor<f64>
  // CHECK-DAG: %[[CONV:.*]] = stablehlo.convert %[[ARG0]]{{.*}} : (tensor<i64>) -> tensor<f64>
  // CHECK: %[[RES:.*]] = stablehlo.multiply %[[NZERO]], %[[CONV]]{{.*}} : tensor<f64>
  // CHECK: return %[[RES]]
  func.func @neg_zero_mul_signed_i64_convert(%arg0: tensor<i64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<f64>
    %1 = stablehlo.multiply %cst, %0 : tensor<f64>
    return %1 : tensor<f64>
  }

  // CHECK-LABEL: func.func @pos_zero_mul_signed_i64_convert
  // CHECK-SAME: (%[[ARG0:.*]]: tensor<i64>)
  // CHECK-DAG: %[[PZERO:.*]] = stablehlo.constant{{.*}} dense<0.000000e+00> : tensor<f64>
  // CHECK-DAG: %[[CONV:.*]] = stablehlo.convert %[[ARG0]]{{.*}} : (tensor<i64>) -> tensor<f64>
  // CHECK: %[[RES:.*]] = stablehlo.multiply %[[PZERO]], %[[CONV]]{{.*}} : tensor<f64>
  // CHECK: return %[[RES]]
  func.func @pos_zero_mul_signed_i64_convert(%arg0: tensor<i64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg0 : (tensor<i64>) -> tensor<f64>
    %1 = stablehlo.multiply %cst, %0 : tensor<f64>
    return %1 : tensor<f64>
  }

  // CHECK-LABEL: func.func @neg_zero_mul_unknown_float
  // CHECK: stablehlo.multiply
  func.func @neg_zero_mul_unknown_float(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f64>
    %0 = stablehlo.multiply %cst, %arg0 : tensor<f64>
    return %0 : tensor<f64>
  }

  // CHECK-LABEL: func.func @neg_zero_mul_unsigned_ui64_convert
  // CHECK: %[[RES:.*]] = stablehlo.constant{{.*}} dense<-0.000000e+00> : tensor<f64>
  // CHECK: return %[[RES]]
  func.func @neg_zero_mul_unsigned_ui64_convert(%arg0: tensor<ui64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f64>
    %0 = stablehlo.convert %arg0 : (tensor<ui64>) -> tensor<f64>
    %1 = stablehlo.multiply %cst, %0 : tensor<f64>
    return %1 : tensor<f64>
  }

  // CHECK-LABEL: func.func @neg_zero_mul_abs
  // CHECK-DEFAULT: stablehlo.multiply
  // CHECK-NONAN: %[[RES:.*]] = stablehlo.constant{{.*}} dense<-0.000000e+00> : tensor<f64>
  // CHECK-NONAN: return %[[RES]]
  func.func @neg_zero_mul_abs(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f64>
    %0 = stablehlo.abs %arg0 : tensor<f64>
    %1 = stablehlo.multiply %cst, %0 : tensor<f64>
    return %1 : tensor<f64>
  }

  // CHECK-LABEL: func.func @pos_zero_mul_abs
  // CHECK-DEFAULT: stablehlo.multiply
  // CHECK-NONAN: %[[RES:.*]] = stablehlo.constant{{.*}} dense<0.000000e+00> : tensor<f64>
  // CHECK-NONAN: return %[[RES]]
  func.func @pos_zero_mul_abs(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.abs %arg0 : tensor<f64>
    %1 = stablehlo.multiply %cst, %0 : tensor<f64>
    return %1 : tensor<f64>
  }

  // CHECK-LABEL: func.func @neg_zero_mul_neg_abs
  // CHECK-DEFAULT: stablehlo.multiply
  // CHECK-NONAN: %[[RES:.*]] = stablehlo.constant{{.*}} dense<0.000000e+00> : tensor<f64>
  // CHECK-NONAN: return %[[RES]]
  func.func @neg_zero_mul_neg_abs(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<-0.000000e+00> : tensor<f64>
    %0 = stablehlo.abs %arg0 : tensor<f64>
    %1 = stablehlo.negate %0 : tensor<f64>
    %2 = stablehlo.multiply %cst, %1 : tensor<f64>
    return %2 : tensor<f64>
  }

  // CHECK-LABEL: func.func @pos_zero_mul_neg_abs
  // CHECK-DEFAULT: stablehlo.multiply
  // CHECK-NONAN: %[[RES:.*]] = stablehlo.constant{{.*}} dense<-0.000000e+00> : tensor<f64>
  // CHECK-NONAN: return %[[RES]]
  func.func @pos_zero_mul_neg_abs(%arg0: tensor<f64>) -> tensor<f64> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.abs %arg0 : tensor<f64>
    %1 = stablehlo.negate %0 : tensor<f64>
    %2 = stablehlo.multiply %cst, %1 : tensor<f64>
    return %2 : tensor<f64>
  }

  // CHECK-LABEL: func.func @int_zero_mul
  // CHECK: %[[RES:.*]] = stablehlo.constant{{.*}} dense<0> : tensor<i64>
  // CHECK: return %[[RES]]
  func.func @int_zero_mul(%arg0: tensor<i64>) -> tensor<i64> {
    %cst = stablehlo.constant dense<0> : tensor<i64>
    %0 = stablehlo.multiply %cst, %arg0 : tensor<i64>
    return %0 : tensor<i64>
  }
}
