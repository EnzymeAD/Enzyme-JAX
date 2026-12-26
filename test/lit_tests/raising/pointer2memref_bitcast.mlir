// RUN: enzymexlamlir-opt --raise-affine-to-stablehlo="err_if_not_fully_raised=false" --split-input-file %s | FileCheck %s

// Constant f32 table viewed as i64 pairs without dlti.dl_spec: must use
// alloc size (64 vs 32 bits, not default ABI alignment 32 == 32), infer
// tensor<3xi64>, reshape to tensor<3x2xf32>, and bitcast_convert (not convert).
module {
  llvm.mlir.global private constant @quad_rule(dense<[[1.0, 2.0], [-0.5, 0.25], [3.5, -4.0]]> : tensor<3x2xf32>) {addr_space = 0 : i32} : !llvm.array<3 x array<2 x f32>>
  func.func private @load_f32_pairs_as_i64(%out: memref<3xi64, 1>) {
    %g = llvm.mlir.addressof @quad_rule : !llvm.ptr
    %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xi64>
    affine.parallel (%i) = (0) to (3) {
      %v = affine.load %m[%i] : memref<?xi64>
      affine.store %v, %out[%i] : memref<3xi64, 1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @load_f32_pairs_as_i64_raised
// CHECK:       %[[CST:.+]] = stablehlo.constant dense<[1.000000e+00, 2.000000e+00, -5.000000e-01, 2.500000e-01, 3.500000e+00, -4.000000e+00]> : tensor<6xf32>
// CHECK-NOT:   stablehlo.convert
// CHECK-NEXT:  %[[R:.+]] = stablehlo.reshape %[[CST]] : (tensor<6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT:  %[[BC:.+]] = stablehlo.bitcast_convert %[[R]] : (tensor<3x2xf32>) -> tensor<3xi64>

// -----

// Static widening view (memref<3xi64> directly, no dynamic dim inference)
// must reshape to tensor<3x2xf32>, not tensor<1x2xf32>.
module {
  llvm.mlir.global private constant @quad_rule(dense<[1.0, 2.0, -0.5, 0.25, 3.5, -4.0]> : tensor<6xf32>) {addr_space = 0 : i32} : !llvm.array<6 x f32>
  func.func private @static_widen(%out: memref<3xi64, 1>) {
    %g = llvm.mlir.addressof @quad_rule : !llvm.ptr
    %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<3xi64>
    affine.parallel (%i) = (0) to (3) {
      %v = affine.load %m[%i] : memref<3xi64>
      affine.store %v, %out[%i] : memref<3xi64, 1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @static_widen_raised
// CHECK:       %[[CST:.+]] = stablehlo.constant {{.*}} : tensor<6xf32>
// CHECK-NEXT:  %[[R:.+]] = stablehlo.reshape %[[CST]] : (tensor<6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT:  %[[BC:.+]] = stablehlo.bitcast_convert %[[R]] : (tensor<3x2xf32>) -> tensor<3xi64>

// -----

// Narrowing across different static ranks (tensor<3xi64> viewed as memref<2x3xf32>):
// bitcast_convert follows the input shape {3, 2}, then reshapes to {2, 3}.
module {
  llvm.mlir.global private constant @packed(dense<[4611686019492741120, 4503599630574944256, 4611686019492741120]> : tensor<3xi64>) {addr_space = 0 : i32} : !llvm.array<3 x i64>
  func.func private @narrow_rank_change(%out: memref<2x3xf32, 1>) {
    %g = llvm.mlir.addressof @packed : !llvm.ptr
    %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<2x3xf32>
    affine.parallel (%i, %j) = (0, 0) to (2, 3) {
      %v = affine.load %m[%i, %j] : memref<2x3xf32>
      affine.store %v, %out[%i, %j] : memref<2x3xf32, 1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @narrow_rank_change_raised
// CHECK:       %[[CST:.+]] = stablehlo.constant {{.*}} : tensor<3xi64>
// CHECK-NEXT:  %[[BC:.+]] = stablehlo.bitcast_convert %[[CST]] : (tensor<3xi64>) -> tensor<3x2xf32>
// CHECK-NEXT:  %[[R:.+]] = stablehlo.reshape %[[BC]] : (tensor<3x2xf32>) -> tensor<2x3xf32>

// -----

// Equal-width view across different static shapes (tensor<6xf64> -> memref<2x3xi64>):
// bitcast_convert on input shape, then reshape.
module {
  llvm.mlir.global private constant @vals(dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : tensor<6xf64>) {addr_space = 0 : i32} : !llvm.array<6 x f64>
  func.func private @same_width_reshape(%out: memref<2x3xi64, 1>) {
    %g = llvm.mlir.addressof @vals : !llvm.ptr
    %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<2x3xi64>
    affine.parallel (%i, %j) = (0, 0) to (2, 3) {
      %v = affine.load %m[%i, %j] : memref<2x3xi64>
      affine.store %v, %out[%i, %j] : memref<2x3xi64, 1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @same_width_reshape_raised
// CHECK:       %[[CST:.+]] = stablehlo.constant {{.*}} : tensor<6xf64>
// CHECK-NEXT:  %[[BC:.+]] = stablehlo.bitcast_convert %[[CST]] : (tensor<6xf64>) -> tensor<6xi64>
// CHECK-NEXT:  %[[R:.+]] = stablehlo.reshape %[[BC]] : (tensor<6xi64>) -> tensor<2x3xi64>

// -----

// Dynamic widening view (tensor<?xf32> -> memref<?xi64>): uses dynamic_reshape
// with dim0 / 2 and trailing 2, then bitcast_convert.
module {
  func.func private @dynamic_widen(%in: memref<?xf32>, %out: memref<3xi64>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<?xf32>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xi64>
    affine.parallel (%i) = (0) to (3) {
      %v = affine.load %m[%i] : memref<?xi64>
      affine.store %v, %out[%i] : memref<3xi64>
    }
    return
  }
}

// CHECK-LABEL: func.func private @dynamic_widen_raised
// CHECK:       %[[SZ:.+]] = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?xf32>) -> tensor<i32>
// CHECK:       %[[DIV:.+]] = stablehlo.divide %[[SZ]], %{{.+}} : tensor<i32>
// CHECK:       %[[DYN:.+]] = stablehlo.dynamic_reshape %arg0, %{{.+}} : (tensor<?xf32>, tensor<2xi32>) -> tensor<?x2xf32>
// CHECK-NEXT:  %[[BC:.+]] = stablehlo.bitcast_convert %[[DYN]] : (tensor<?x2xf32>) -> tensor<?xi64>

// -----

// Byte-stored i1 viewed as i8/i32 and vice versa, plus i1 -> i1.
module {
  llvm.mlir.global private constant @flags(dense<[true, false, true, false]> : tensor<4xi1>) {addr_space = 0 : i32} : !llvm.array<4 x i1>
  llvm.mlir.global private constant @packed_bools(dense<[65537]> : tensor<1xi32>) {addr_space = 0 : i32} : !llvm.array<1 x i32>
  func.func private @bool_roundtrips(%o8: memref<4xi8, 1>, %o32: memref<1xi32, 1>, %o1: memref<4xi1, 1>, %o1_same: memref<4xi1, 1>) {
    %g = llvm.mlir.addressof @flags : !llvm.ptr
    %m8 = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xi8>
    %m32 = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xi32>
    %m1_same = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<4xi1>
    %gp = llvm.mlir.addressof @packed_bools : !llvm.ptr
    %m1 = "enzymexla.pointer2memref"(%gp) : (!llvm.ptr) -> memref<?xi1>
    affine.parallel (%i) = (0) to (4) {
      %v8 = affine.load %m8[%i] : memref<?xi8>
      affine.store %v8, %o8[%i] : memref<4xi8, 1>
      %v1 = affine.load %m1[%i] : memref<?xi1>
      affine.store %v1, %o1[%i] : memref<4xi1, 1>
      %vs = affine.load %m1_same[%i] : memref<4xi1>
      affine.store %vs, %o1_same[%i] : memref<4xi1, 1>
    }
    affine.parallel (%j) = (0) to (1) {
      %w = affine.load %m32[%j] : memref<?xi32>
      affine.store %w, %o32[%j] : memref<1xi32, 1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @bool_roundtrips_raised
// CHECK-DAG:   stablehlo.convert %{{.+}} : (tensor<4xi1>) -> tensor<4xi8>
// CHECK-DAG:   stablehlo.bitcast_convert %{{.+}} : (tensor<1x4xi8>) -> tensor<1xi32>
// CHECK-DAG:   stablehlo.bitcast_convert %{{.+}} : (tensor<1xi32>) -> tensor<1x4xi8>
// CHECK-DAG:   stablehlo.convert %{{.+}} : (tensor<4xi8>) -> tensor<4xi1>
// CHECK-DAG:   stablehlo.bitcast_convert %{{.+}} : (tensor<4xi1>) -> tensor<4xi1>

// -----

// 8-bit float (f8E4M3FN) viewed as i32 uses DataLayout bit sizes without
// requiring AutoDiffTypeInterface on the element type.
module {
  func.func private @f8_to_i32(%in: memref<4xf8E4M3FN>, %out: memref<1xi32>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<4xf8E4M3FN>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xi32>
    affine.parallel (%i) = (0) to (1) {
      %v = affine.load %m[%i] : memref<?xi32>
      affine.store %v, %out[%i] : memref<1xi32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @f8_to_i32_raised
// CHECK:       %[[R:.+]] = stablehlo.reshape %arg0 : (tensor<4xf8E4M3FN>) -> tensor<1x4xf8E4M3FN>
// CHECK-NEXT:  %[[BC:.+]] = stablehlo.bitcast_convert %[[R]] : (tensor<1x4xf8E4M3FN>) -> tensor<1xi32>

// -----

// 0-D scalar f64 viewed as 2xf32.
module {
  func.func private @scalar_f64_to_2xf32(%in: memref<f64>, %out: memref<2xf32>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<f64>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf32>
    affine.parallel (%i) = (0) to (2) {
      %v = affine.load %m[%i] : memref<?xf32>
      affine.store %v, %out[%i] : memref<2xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @scalar_f64_to_2xf32_raised
// CHECK:       %[[BC:.+]] = stablehlo.bitcast_convert %arg0 : (tensor<f64>) -> tensor<2xf32>

// -----

// Negative: dynamic input last dim with static target last dim must not raise.
module {
  func.func private @dyn_last_to_static_last_reject(%in: memref<2x?xf32>, %out: memref<1x3xi64>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<2x?xf32>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?x3xi64>
    affine.parallel (%j) = (0) to (3) {
      %v = affine.load %m[0, %j] : memref<?x3xi64>
      affine.store %v, %out[0, %j] : memref<1x3xi64>
    }
    return
  }
}

// CHECK-LABEL: func.func private @dyn_last_to_static_last_reject
// CHECK-NOT:   _raised
// CHECK:       "enzymexla.pointer2memref"

// -----

// Negative: padded type (i24 has alloc size 4 bytes != 24 bits) viewed as i8
// must not raise.
module {
  func.func private @padded_i24_reject(%in: memref<4xi24>, %out: memref<16xi8>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<4xi24>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xi8>
    affine.parallel (%i) = (0) to (16) {
      %v = affine.load %m[%i] : memref<?xi8>
      affine.store %v, %out[%i] : memref<16xi8>
    }
    return
  }
}

// CHECK-LABEL: func.func private @padded_i24_reject
// CHECK-NOT:   _raised
// CHECK:       "enzymexla.pointer2memref"

// -----

// Negative: real-to-complex view must not raise.
module {
  func.func private @real_to_complex_reject(%in: memref<4xf32>, %out: memref<2xcomplex<f32>>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<4xf32>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<2xcomplex<f32>>
    affine.parallel (%i) = (0) to (2) {
      %v = affine.load %m[%i] : memref<2xcomplex<f32>>
      affine.store %v, %out[%i] : memref<2xcomplex<f32>>
    }
    return
  }
}

// CHECK-LABEL: func.func private @real_to_complex_reject
// CHECK-NOT:   _raised
// CHECK:       "enzymexla.pointer2memref"
