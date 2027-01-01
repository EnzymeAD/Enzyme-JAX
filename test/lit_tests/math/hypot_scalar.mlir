// RUN: enzymexlamlir-opt %s --lower-enzymexla-math | FileCheck %s

// Scalar operands, as in a kernel that is not raised to StableHLO, lower to
// arith and math.

func.func @hypot_f32(%x: f32, %y: f32) -> f32 {
  %r = enzymexla.math.hypot %x, %y : (f32, f32) -> f32
  return %r : f32
}

// CHECK-LABEL: func.func @hypot_f32
// CHECK-SAME:    (%[[X:.+]]: f32, %[[Y:.+]]: f32) -> f32
// CHECK-DAG:     %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:     %[[ONE:.+]] = arith.constant 1.000000e+00 : f32
// CHECK-DAG:     %[[INF:.+]] = arith.constant 0x7F800000 : f32
// CHECK:         %[[ABSX:.+]] = math.absf %[[X]] : f32
// CHECK-NEXT:    %[[ABSY:.+]] = math.absf %[[Y]] : f32
// CHECK-NEXT:    %[[HI:.+]] = arith.maximumf %[[ABSX]], %[[ABSY]] : f32
// CHECK-NEXT:    %[[LO:.+]] = arith.minimumf %[[ABSX]], %[[ABSY]] : f32
// CHECK-NEXT:    %[[RATIO:.+]] = arith.divf %[[LO]], %[[HI]] : f32
// CHECK-NEXT:    %[[SQUARE:.+]] = arith.mulf %[[RATIO]], %[[RATIO]] : f32
// CHECK-NEXT:    %[[SUM:.+]] = arith.addf %[[SQUARE]], %[[ONE]] : f32
// CHECK-NEXT:    %[[ROOT:.+]] = math.sqrt %[[SUM]] : f32
// CHECK-NEXT:    %[[SCALED:.+]] = arith.mulf %[[HI]], %[[ROOT]] : f32
// CHECK-NEXT:    %[[ISZERO:.+]] = arith.cmpf oeq, %[[HI]], %[[ZERO]] : f32
// CHECK-NEXT:    %[[FINITE:.+]] = arith.select %[[ISZERO]], %[[ZERO]], %[[SCALED]] : f32
// CHECK-NEXT:    %[[XINF:.+]] = arith.cmpf oeq, %[[ABSX]], %[[INF]] : f32
// CHECK-NEXT:    %[[YINF:.+]] = arith.cmpf oeq, %[[ABSY]], %[[INF]] : f32
// CHECK-NEXT:    %[[ISINF:.+]] = arith.ori %[[XINF]], %[[YINF]] : i1
// CHECK-NEXT:    %[[RES:.+]] = arith.select %[[ISINF]], %[[INF]], %[[FINITE]] : f32
// CHECK-NEXT:    return %[[RES]] : f32

// The op also sits in the functions of GPU modules.
gpu.module @kernels {
  llvm.func @hypot_f64(%x: f64, %y: f64) -> f64 {
    %r = enzymexla.math.hypot %x, %y : (f64, f64) -> f64
    llvm.return %r : f64
  }
}

// CHECK-LABEL: llvm.func @hypot_f64
// CHECK-NOT:     enzymexla.math.hypot
// CHECK:         math.sqrt %{{.+}} : f64
// CHECK-NOT:     enzymexla.math.hypot
// CHECK:         llvm.return %{{.+}} : f64

// The lowered ops fold on constants, which checks the values.

// hypot(3, 4), hypot(0, 0), and arguments whose squares overflow or underflow.
func.func @finite_f32() -> (f32, f32, f32, f32) {
  %zero = arith.constant 0.0 : f32
  %three = arith.constant 3.0 : f32
  %four = arith.constant -4.0 : f32
  %large = arith.constant 3.0e37 : f32
  %large4 = arith.constant 4.0e37 : f32
  %small = arith.constant 3.0e-30 : f32
  %small4 = arith.constant 4.0e-30 : f32
  %0 = enzymexla.math.hypot %three, %four : (f32, f32) -> f32
  %1 = enzymexla.math.hypot %zero, %zero : (f32, f32) -> f32
  %2 = enzymexla.math.hypot %large, %large4 : (f32, f32) -> f32
  %3 = enzymexla.math.hypot %small, %small4 : (f32, f32) -> f32
  return %0, %1, %2, %3 : f32, f32, f32, f32
}

// CHECK-LABEL: func.func @finite_f32
// CHECK-DAG:     %[[R0:.+]] = arith.constant 5.000000e+00 : f32
// CHECK-DAG:     %[[R1:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:     %[[R2:.+]] = arith.constant {{5.0000.*e\+37|4.9999.*e\+37}} : f32
// CHECK-DAG:     %[[R3:.+]] = arith.constant {{5.0000.*e-30|4.9999.*e-30}} : f32
// CHECK:         return %[[R0]], %[[R1]], %[[R2]], %[[R3]] : f32, f32, f32, f32

func.func @finite_f64() -> (f64, f64) {
  %large = arith.constant 3.0e307 : f64
  %large4 = arith.constant 4.0e307 : f64
  %small = arith.constant 3.0e-300 : f64
  %small4 = arith.constant 4.0e-300 : f64
  %0 = enzymexla.math.hypot %large, %large4 : (f64, f64) -> f64
  %1 = enzymexla.math.hypot %small, %small4 : (f64, f64) -> f64
  return %0, %1 : f64, f64
}

// CHECK-LABEL: func.func @finite_f64
// CHECK-DAG:     %[[R0:.+]] = arith.constant {{5.0000.*e\+307|4.9999.*e\+307}} : f64
// CHECK-DAG:     %[[R1:.+]] = arith.constant {{5.0000.*e-300|4.9999.*e-300}} : f64
// CHECK:         return %[[R0]], %[[R1]] : f64, f64

// +inf if either argument is infinite, even if the other is NaN.
func.func @infinite() -> (f32, f32, f32, f32) {
  %three = arith.constant 3.0 : f32
  %inf = arith.constant 0x7F800000 : f32
  %neginf = arith.constant 0xFF800000 : f32
  %nan = arith.constant 0x7FC00000 : f32
  %0 = enzymexla.math.hypot %inf, %inf : (f32, f32) -> f32
  %1 = enzymexla.math.hypot %neginf, %nan : (f32, f32) -> f32
  %2 = enzymexla.math.hypot %nan, %inf : (f32, f32) -> f32
  %3 = enzymexla.math.hypot %three, %neginf : (f32, f32) -> f32
  return %0, %1, %2, %3 : f32, f32, f32, f32
}

// CHECK-LABEL: func.func @infinite
// CHECK:         %[[INF:.+]] = arith.constant 0x7F800000 : f32
// CHECK:         return %[[INF]], %[[INF]], %[[INF]], %[[INF]] : f32, f32, f32, f32

// NaN otherwise, also next to a zero.
func.func @nan() -> (f32, f32) {
  %zero = arith.constant 0.0 : f32
  %three = arith.constant 3.0 : f32
  %nan = arith.constant 0x7FC00000 : f32
  %0 = enzymexla.math.hypot %zero, %nan : (f32, f32) -> f32
  %1 = enzymexla.math.hypot %nan, %three : (f32, f32) -> f32
  return %0, %1 : f32, f32
}

// CHECK-LABEL: func.func @nan
// CHECK:         %[[NAN:.+]] = arith.constant 0x7FC00000 : f32
// CHECK:         return %[[NAN]], %[[NAN]] : f32, f32
