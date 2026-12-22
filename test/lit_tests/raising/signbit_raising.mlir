// RUN: enzymexlamlir-opt --libdevice-funcs-raise %s | FileCheck %s
// RUN: enzymexlamlir-opt --libdevice-funcs-raise --raise-affine-to-stablehlo --arith-raise %s | FileCheck %s --check-prefix=STABLEHLO

module {
  llvm.func @__nv_signbitf(f32) -> i32
  llvm.func @__nv_signbitd(f64) -> i32

  // CHECK-LABEL: func.func @signbit_f32(
  // CHECK:         %[[ZERO:.+]] = arith.constant 0 : i32
  // CHECK:         %[[X:.+]] = affine.load
  // CHECK-NEXT:    %[[BITS:.+]] = arith.bitcast %[[X]] : f32 to i32
  // CHECK-NEXT:    %[[SIGN:.+]] = arith.cmpi slt, %[[BITS]], %[[ZERO]] : i32
  // CHECK-NEXT:    %[[RES:.+]] = arith.extui %[[SIGN]] : i1 to i32
  // CHECK-NEXT:    affine.store %[[RES]],
  func.func @signbit_f32(%x: memref<64xf32>, %out: memref<64xi32>) {
    affine.parallel (%i) = (0) to (64) {
      %xv = affine.load %x[%i] : memref<64xf32>
      %r = llvm.call @__nv_signbitf(%xv) : (f32) -> i32
      affine.store %r, %out[%i] : memref<64xi32>
    }
    return
  }

  // CHECK-LABEL: func.func @signbit_f64(
  // CHECK:         %[[ZERO:.+]] = arith.constant 0 : i64
  // CHECK:         %[[X:.+]] = affine.load
  // CHECK-NEXT:    %[[BITS:.+]] = arith.bitcast %[[X]] : f64 to i64
  // CHECK-NEXT:    %[[SIGN:.+]] = arith.cmpi slt, %[[BITS]], %[[ZERO]] : i64
  // CHECK-NEXT:    %[[RES:.+]] = arith.extui %[[SIGN]] : i1 to i32
  // CHECK-NEXT:    affine.store %[[RES]],
  func.func @signbit_f64(%x: memref<64xf64>, %out: memref<64xi32>) {
    affine.parallel (%i) = (0) to (64) {
      %xv = affine.load %x[%i] : memref<64xf64>
      %r = llvm.call @__nv_signbitd(%xv) : (f64) -> i32
      affine.store %r, %out[%i] : memref<64xi32>
    }
    return
  }
}

// STABLEHLO-LABEL: func.func private @signbit_f64_raised(
// STABLEHLO-SAME:      %[[X:.+]]: tensor<64xf64>,
// STABLEHLO:         %[[BITS:.+]] = stablehlo.bitcast_convert %[[X]] : (tensor<64xf64>) -> tensor<64xi64>
// STABLEHLO:         %[[SIGN:.+]] = stablehlo.compare LT, %[[BITS]], %{{.+}}, SIGNED
// STABLEHLO:         stablehlo.convert %[[SIGN]] : (tensor<64xi1>) -> tensor<64xi32>

// STABLEHLO-LABEL: func.func private @signbit_f32_raised(
// STABLEHLO-SAME:      %[[X:.+]]: tensor<64xf32>,
// STABLEHLO:         %[[BITS:.+]] = stablehlo.bitcast_convert %[[X]] : (tensor<64xf32>) -> tensor<64xi32>
// STABLEHLO:         %[[SIGN:.+]] = stablehlo.compare LT, %[[BITS]], %{{.+}}, SIGNED
// STABLEHLO:         stablehlo.convert %[[SIGN]] : (tensor<64xi1>) -> tensor<64xi32>
