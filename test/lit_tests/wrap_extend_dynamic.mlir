// RUN: enzymexlamlir-opt %s | FileCheck %s

// The inferred result type of a wrap or an extend keeps a dynamic dimension
// dynamic instead of adding the halo sizes to the dynamic-size sentinel.

func.func @wrap_dynamic(%x: tensor<?x8xf64>) -> tensor<?x8xf64> {
  %0 = "enzymexla.wrap"(%x) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x8xf64>
  return %0 : tensor<?x8xf64>
}

// CHECK-LABEL: func.func @wrap_dynamic
// CHECK: "enzymexla.wrap"(%{{.+}}) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x8xf64>

func.func @wrap_static_dim_of_dynamic_tensor(%x: tensor<?x8xf64>) -> tensor<?x11xf64> {
  %0 = "enzymexla.wrap"(%x) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x11xf64>
  return %0 : tensor<?x11xf64>
}

// CHECK-LABEL: func.func @wrap_static_dim_of_dynamic_tensor
// CHECK: "enzymexla.wrap"(%{{.+}}) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x11xf64>

func.func @extend_dynamic(%x: tensor<?x8xf64>) -> tensor<?x8xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x8xf64>
  return %0 : tensor<?x8xf64>
}

// CHECK-LABEL: func.func @extend_dynamic
// CHECK: "enzymexla.extend"(%{{.+}}) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x8xf64>

func.func @extend_static_dim_of_dynamic_tensor(%x: tensor<?x8xf64>) -> tensor<?x11xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x11xf64>
  return %0 : tensor<?x11xf64>
}

// CHECK-LABEL: func.func @extend_static_dim_of_dynamic_tensor
// CHECK: "enzymexla.extend"(%{{.+}}) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 2 : i64}> : (tensor<?x8xf64>) -> tensor<?x11xf64>
