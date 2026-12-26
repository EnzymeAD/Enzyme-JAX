// RUN: enzymexlamlir-opt %s --arith-raise="stablehlo=true" --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt %s --arith-raise="stablehlo=false" --split-input-file | FileCheck %s --check-prefix=MHLO
// RUN: enzymexlamlir-opt %s --arith-raise="stablehlo=true" --enzyme-hlo-opt --split-input-file | FileCheck %s --check-prefix=OPT

// Unknown signless operands may have the MSB set, so unsigned binary ops must
// bitcast to uiN, perform the op on unsigned types, and bitcast back to iN.
func.func @unsigned_binary_i8(%a: tensor<4xi8>, %b: tensor<4xi8>) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>) {
  %0 = arith.divui %a, %b : tensor<4xi8>
  %1 = arith.remui %a, %b : tensor<4xi8>
  %2 = arith.maxui %a, %b : tensor<4xi8>
  %3 = arith.minui %a, %b : tensor<4xi8>
  return %0, %1, %2, %3 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>
}

// CHECK-LABEL: func.func @unsigned_binary_i8
// CHECK:       stablehlo.bitcast_convert %arg0 : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:       stablehlo.bitcast_convert %arg1 : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:       stablehlo.divide {{.*}} : tensor<4xui8>
// CHECK:       stablehlo.bitcast_convert {{.*}} : (tensor<4xui8>) -> tensor<4xi8>
// CHECK:       stablehlo.remainder {{.*}} : tensor<4xui8>
// CHECK:       stablehlo.maximum {{.*}} : tensor<4xui8>
// CHECK:       stablehlo.minimum {{.*}} : tensor<4xui8>

// MHLO-LABEL:  func.func @unsigned_binary_i8
// MHLO:        mhlo.bitcast_convert %arg0 : (tensor<4xi8>) -> tensor<4xui8>
// MHLO:        mhlo.divide {{.*}} : tensor<4xui8>
// MHLO:        mhlo.remainder {{.*}} : tensor<4xui8>
// MHLO:        mhlo.maximum {{.*}} : tensor<4xui8>
// MHLO:        mhlo.minimum {{.*}} : tensor<4xui8>

// OPT-LABEL:   func.func @unsigned_binary_i8
// OPT:         stablehlo.divide {{.*}} : tensor<4xui8>
// OPT:         stablehlo.remainder {{.*}} : tensor<4xui8>
// OPT:         stablehlo.maximum {{.*}} : tensor<4xui8>
// OPT:         stablehlo.minimum {{.*}} : tensor<4xui8>

// -----

// Sub-byte supported widths (i2, i4) raise cleanly via ui2/ui4, while
// unsupported widths (i3, i128) are left unraised.
func.func @subbyte_and_unsupported(%a2: tensor<2xi2>, %b2: tensor<2xi2>, %a4: tensor<2xi4>, %b4: tensor<2xi4>, %a3: tensor<2xi3>, %b3: tensor<2xi3>) -> (tensor<2xi2>, tensor<2xi4>, tensor<2xi3>) {
  %0 = arith.divui %a2, %b2 : tensor<2xi2>
  %1 = arith.maxui %a4, %b4 : tensor<2xi4>
  %2 = arith.divui %a3, %b3 : tensor<2xi3>
  return %0, %1, %2 : tensor<2xi2>, tensor<2xi4>, tensor<2xi3>
}

// CHECK-LABEL: func.func @subbyte_and_unsupported
// CHECK:       stablehlo.divide {{.*}} : tensor<2xui2>
// CHECK:       stablehlo.maximum {{.*}} : tensor<2xui4>
// CHECK:       arith.divui %arg4, %arg5 : tensor<2xi3>

// MHLO-LABEL:  func.func @subbyte_and_unsupported
// MHLO:        mhlo.divide {{.*}} : tensor<2xui2>
// MHLO:        mhlo.maximum {{.*}} : tensor<2xui4>
// MHLO:        arith.divui %arg4, %arg5 : tensor<2xi3>

// OPT-LABEL:   func.func @subbyte_and_unsupported
// OPT:         stablehlo.divide {{.*}} : tensor<2xui2>
// OPT:         stablehlo.maximum {{.*}} : tensor<2xui4>
// OPT:         arith.divui %arg4, %arg5 : tensor<2xi3>

// -----

// Provably non-negative operands (e.g. iota and non-negative constant) skip
// the unsigned bitcast wrappers.
func.func @provably_nonneg_i64() -> (tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>) {
  %i = stablehlo.iota dim = 0 : tensor<8xi64>
  %c3 = stablehlo.constant dense<3> : tensor<8xi64>
  %0 = arith.divui %i, %c3 : tensor<8xi64>
  %1 = arith.remui %i, %c3 : tensor<8xi64>
  %2 = arith.maxui %i, %c3 : tensor<8xi64>
  %3 = arith.minui %i, %c3 : tensor<8xi64>
  return %0, %1, %2, %3 : tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>
}

// CHECK-LABEL: func.func @provably_nonneg_i64
// CHECK-NOT:   stablehlo.bitcast_convert
// CHECK:       stablehlo.divide {{.*}} : tensor<8xi64>
// CHECK:       stablehlo.remainder {{.*}} : tensor<8xi64>
// CHECK:       stablehlo.maximum {{.*}} : tensor<8xi64>
// CHECK:       stablehlo.minimum {{.*}} : tensor<8xi64>

// MHLO-LABEL:  func.func @provably_nonneg_i64
// MHLO-NOT:    mhlo.bitcast_convert
// MHLO:        mhlo.divide {{.*}} : tensor<8xi64>
// MHLO:        mhlo.remainder {{.*}} : tensor<8xi64>
// MHLO:        mhlo.maximum {{.*}} : tensor<8xi64>
// MHLO:        mhlo.minimum {{.*}} : tensor<8xi64>

// OPT-LABEL:   func.func @provably_nonneg_i64
// OPT-NOT:     stablehlo.bitcast_convert

// -----

// Wrapping addition of non-negative i8 constants (100 + 100 = -56 = 200u8) is
// NOT provably non-negative and must keep the unsigned bitcast wrappers.
func.func @wrapping_add_not_nonneg() -> tensor<2xi8> {
  %c100 = stablehlo.constant dense<100> : tensor<2xi8>
  %c2 = stablehlo.constant dense<2> : tensor<2xi8>
  %sum = stablehlo.add %c100, %c100 : tensor<2xi8>
  %q = arith.divui %sum, %c2 : tensor<2xi8>
  return %q : tensor<2xi8>
}

// CHECK-LABEL: func.func @wrapping_add_not_nonneg
// CHECK:       stablehlo.bitcast_convert {{.*}} : (tensor<2xi8>) -> tensor<2xui8>
// CHECK:       stablehlo.divide {{.*}} : tensor<2xui8>
// CHECK:       stablehlo.bitcast_convert {{.*}} : (tensor<2xui8>) -> tensor<2xi8>

// MHLO-LABEL:  func.func @wrapping_add_not_nonneg
// MHLO:        mhlo.divide {{.*}} : tensor<2xui8>

// OPT-LABEL:   func.func @wrapping_add_not_nonneg
// OPT-NOT:     dense<-28>
// OPT:         stablehlo.divide {{.*}} : tensor<2xui8>

// -----

// BitcastConvertUnsignedOpSimplify folds unsigned ui64 ops back to signed i64
// once enzyme-hlo-opt proves both operands are non-negative, for both
// bitcast-wrapped operands and explicit unsigned constants (while keeping
// unsigned constants with MSB set such as 200u8 as unsigned).
func.func @bitcast_unsigned_nonneg_folds(%x: tensor<8xi64>, %y: tensor<4xi8>) -> (tensor<8xi64>, tensor<8xi64>, tensor<4xi8>) {
  %c0 = stablehlo.constant dense<0> : tensor<8xi64>
  %c7 = stablehlo.constant dense<7> : tensor<8xi64>
  %c10 = stablehlo.constant dense<10> : tensor<8xi64>
  %c10u = stablehlo.constant dense<10> : tensor<8xui64>
  %clamped = stablehlo.clamp %c0, %x, %c7 : tensor<8xi64>
  %u0 = stablehlo.bitcast_convert %clamped : (tensor<8xi64>) -> tensor<8xui64>
  %u1 = stablehlo.bitcast_convert %c10 : (tensor<8xi64>) -> tensor<8xui64>
  %q = stablehlo.divide %u0, %u1 : tensor<8xui64>
  %r = stablehlo.remainder %u0, %c10u : tensor<8xui64>
  %qs = stablehlo.bitcast_convert %q : (tensor<8xui64>) -> tensor<8xi64>
  %rs = stablehlo.bitcast_convert %r : (tensor<8xui64>) -> tensor<8xi64>

  %c0_8 = stablehlo.constant dense<0> : tensor<4xi8>
  %c10_8 = stablehlo.constant dense<10> : tensor<4xi8>
  %cy = stablehlo.clamp %c0_8, %y, %c10_8 : tensor<4xi8>
  %uy = stablehlo.bitcast_convert %cy : (tensor<4xi8>) -> tensor<4xui8>
  %c200u = stablehlo.constant dense<200> : tensor<4xui8>
  %m = stablehlo.maximum %uy, %c200u : tensor<4xui8>
  %ms = stablehlo.bitcast_convert %m : (tensor<4xui8>) -> tensor<4xi8>
  return %qs, %rs, %ms : tensor<8xi64>, tensor<8xi64>, tensor<4xi8>
}

// CHECK-LABEL: func.func @bitcast_unsigned_nonneg_folds
// CHECK:       stablehlo.divide {{.*}} : tensor<8xui64>

// MHLO-LABEL:  func.func @bitcast_unsigned_nonneg_folds
// MHLO:        stablehlo.divide {{.*}} : tensor<8xui64>

// OPT-LABEL:   func.func @bitcast_unsigned_nonneg_folds
// OPT-NOT:     stablehlo.divide
// OPT-NOT:     stablehlo.remainder
// OPT-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<8xi64>
// OPT-DAG:     %[[CLAMP:.+]] = stablehlo.clamp {{.*}} : tensor<8xi64>
// OPT:         stablehlo.maximum {{.*}} : tensor<4xui8>
// OPT:         return %[[C0]], %[[CLAMP]]

// -----

// Non-entry CFG block arguments must not read entry-block enzymexla.bounds
// (nor assert OOB when the non-entry block has more arguments than the func).
func.func @non_entry_block_arg_bounds(
    %arg0: tensor<4xi8> {enzymexla.bounds = [0 : i8, 10 : i8]},
    %cond: i1) -> tensor<4xi8> {
  %neg = stablehlo.constant dense<-56> : tensor<4xi8>
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  cf.cond_br %cond, ^bb1(%arg0, %c2, %c2 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>),
                    ^bb1(%neg, %c2, %c2 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>)
^bb1(%x: tensor<4xi8>, %y: tensor<4xi8>, %z: tensor<4xi8>):
  %q = arith.divui %x, %z : tensor<4xi8>
  return %q : tensor<4xi8>
}

// CHECK-LABEL: func.func @non_entry_block_arg_bounds
// CHECK:       ^bb1(%[[X:.+]]: tensor<4xi8>, %{{.+}}: tensor<4xi8>, %[[Z:.+]]: tensor<4xi8>):
// CHECK:         stablehlo.bitcast_convert %[[X]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         stablehlo.bitcast_convert %[[Z]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         stablehlo.divide {{.*}} : tensor<4xui8>

// MHLO-LABEL:  func.func @non_entry_block_arg_bounds
// MHLO:        mhlo.divide {{.*}} : tensor<4xui8>

// OPT-LABEL:   func.func @non_entry_block_arg_bounds
// OPT:         stablehlo.divide {{.*}} : tensor<4xui8>

// -----

// 1-bit unsigned binary ops avoid illegal ui1/i1 divide/remainder ops.
func.func @unsigned_binary_i1(%a: tensor<?xi1>, %b: tensor<?xi1>) -> (tensor<?xi1>, tensor<?xi1>, tensor<?xi1>, tensor<?xi1>) {
  %0 = arith.divui %a, %b : tensor<?xi1>
  %1 = arith.remui %a, %b : tensor<?xi1>
  %2 = arith.maxui %a, %b : tensor<?xi1>
  %3 = arith.minui %a, %b : tensor<?xi1>
  return %0, %1, %2, %3 : tensor<?xi1>, tensor<?xi1>, tensor<?xi1>, tensor<?xi1>
}

// CHECK-LABEL: func.func @unsigned_binary_i1
// CHECK-NOT:   stablehlo.divide
// CHECK-NOT:   stablehlo.remainder
// CHECK-NOT:   stablehlo.bitcast_convert
// CHECK:       %[[ZERO:.+]] = stablehlo.xor %arg0, %arg0 : tensor<?xi1>
// CHECK:       %[[MAX:.+]] = stablehlo.maximum %arg0, %arg1 : tensor<?xi1>
// CHECK:       %[[MIN:.+]] = stablehlo.minimum %arg0, %arg1 : tensor<?xi1>
// CHECK:       return %arg0, %[[ZERO]], %[[MAX]], %[[MIN]]

// MHLO-LABEL:  func.func @unsigned_binary_i1
// MHLO-NOT:    mhlo.divide
// MHLO-NOT:    mhlo.remainder
// MHLO:        mhlo.xor %arg0, %arg0 : tensor<?xi1>
// MHLO:        mhlo.maximum %arg0, %arg1 : tensor<?xi1>
// MHLO:        mhlo.minimum %arg0, %arg1 : tensor<?xi1>

// OPT-LABEL:   func.func @unsigned_binary_i1
// OPT-NOT:     stablehlo.divide
// OPT-NOT:     stablehlo.remainder
// OPT:         return %arg0
