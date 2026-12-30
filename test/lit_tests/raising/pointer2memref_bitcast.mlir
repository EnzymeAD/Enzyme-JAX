// RUN: enzymexlamlir-opt --raise-affine-to-stablehlo="err_if_not_fully_raised=false" --split-input-file %s | FileCheck %s

// With no data layout attached, an i64 still spans two f32: the table of pairs
// is read as 3 elements and bitcast, not value-converted.
module {
  llvm.mlir.global private constant @pairs(dense<[[1.0, 2.0], [-0.5, 0.25], [3.5, -4.0]]> : tensor<3x2xf32>) {addr_space = 0 : i32} : !llvm.array<3 x array<2 x f32>>
  func.func private @widen(%out: memref<3xi64, 1>) {
    %g = llvm.mlir.addressof @pairs : !llvm.ptr
    %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xi64>
    affine.parallel (%i) = (0) to (3) {
      %v = affine.load %m[%i] : memref<?xi64>
      affine.store %v, %out[%i] : memref<3xi64, 1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @widen_raised(
// CHECK:         %[[TABLE:.+]] = stablehlo.constant {{.+}} : tensor<6xf32>
// CHECK-NEXT:    %[[PAIRS:.+]] = stablehlo.reshape %[[TABLE]] : (tensor<6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT:    stablehlo.bitcast_convert %[[PAIRS]] : (tensor<3x2xf32>) -> tensor<3xi64>

// -----

// The bitcast to a narrower element follows the shape of the buffer, whatever
// the rank of the view.
module {
  func.func private @narrow(%in: memref<3xi64>, %out: memref<2x3xf32>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<3xi64>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<2x3xf32>
    affine.parallel (%i, %j) = (0, 0) to (2, 3) {
      %v = affine.load %m[%i, %j] : memref<2x3xf32>
      affine.store %v, %out[%i, %j] : memref<2x3xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @narrow_raised(
// CHECK-SAME:    %[[IN:.+]]: tensor<3xi64>,
// CHECK:         %[[SPLIT:.+]] = stablehlo.bitcast_convert %[[IN]] : (tensor<3xi64>) -> tensor<3x2xf32>
// CHECK-NEXT:    stablehlo.reshape %[[SPLIT]] : (tensor<3x2xf32>) -> tensor<2x3xf32>

// -----

// So does the bitcast to an element of the same width.
module {
  func.func private @same_width(%in: memref<6xf64>, %out: memref<2x3xi64>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<6xf64>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<2x3xi64>
    affine.parallel (%i, %j) = (0, 0) to (2, 3) {
      %v = affine.load %m[%i, %j] : memref<2x3xi64>
      affine.store %v, %out[%i, %j] : memref<2x3xi64>
    }
    return
  }
}

// CHECK-LABEL: func.func private @same_width_raised(
// CHECK-SAME:    %[[IN:.+]]: tensor<6xf64>,
// CHECK:         %[[BITS:.+]] = stablehlo.bitcast_convert %[[IN]] : (tensor<6xf64>) -> tensor<6xi64>
// CHECK-NEXT:    stablehlo.reshape %[[BITS]] : (tensor<6xi64>) -> tensor<2x3xi64>

// -----

// A dynamic dimension is rescaled at runtime.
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

// CHECK-LABEL: func.func private @dynamic_widen_raised(
// CHECK-SAME:    %[[IN:.+]]: tensor<?xf32>,
// CHECK:         %[[SIZE:.+]] = stablehlo.get_dimension_size %[[IN]], dim = 0
// CHECK:         stablehlo.divide %[[SIZE]], %{{.+}} : tensor<i32>
// CHECK:         %[[PAIRS:.+]] = stablehlo.dynamic_reshape %[[IN]], %{{.+}} : (tensor<?xf32>, tensor<2xi32>) -> tensor<?x2xf32>
// CHECK-NEXT:    stablehlo.bitcast_convert %[[PAIRS]] : (tensor<?x2xf32>) -> tensor<?xi64>

// -----

// A byte-sized i1 is viewed through the i8 it is stored as.
module {
  func.func private @bool_to_i32(%in: memref<4xi1>, %out: memref<1xi32>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<4xi1>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xi32>
    affine.parallel (%i) = (0) to (1) {
      %v = affine.load %m[%i] : memref<?xi32>
      affine.store %v, %out[%i] : memref<1xi32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @bool_to_i32_raised(
// CHECK-SAME:    %[[IN:.+]]: tensor<4xi1>,
// CHECK:         %[[BYTES:.+]] = stablehlo.convert %[[IN]] : (tensor<4xi1>) -> tensor<4xi8>
// CHECK-NEXT:    %[[WORDS:.+]] = stablehlo.reshape %[[BYTES]] : (tensor<4xi8>) -> tensor<1x4xi8>
// CHECK-NEXT:    stablehlo.bitcast_convert %[[WORDS]] : (tensor<1x4xi8>) -> tensor<1xi32>

// -----

module {
  func.func private @i32_to_bool(%in: memref<1xi32>, %out: memref<4xi1>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<1xi32>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xi1>
    affine.parallel (%i) = (0) to (4) {
      %v = affine.load %m[%i] : memref<?xi1>
      affine.store %v, %out[%i] : memref<4xi1>
    }
    return
  }
}

// CHECK-LABEL: func.func private @i32_to_bool_raised(
// CHECK-SAME:    %[[IN:.+]]: tensor<1xi32>,
// CHECK:         %[[SPLIT:.+]] = stablehlo.bitcast_convert %[[IN]] : (tensor<1xi32>) -> tensor<1x4xi8>
// CHECK-NEXT:    %[[BYTES:.+]] = stablehlo.reshape %[[SPLIT]] : (tensor<1x4xi8>) -> tensor<4xi8>
// CHECK-NEXT:    stablehlo.convert %[[BYTES]] : (tensor<4xi8>) -> tensor<4xi1>

// -----

// An 8-bit float raises like any other element type.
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

// CHECK-LABEL: func.func private @f8_to_i32_raised(
// CHECK-SAME:    %[[IN:.+]]: tensor<4xf8E4M3FN>,
// CHECK:         %[[WORDS:.+]] = stablehlo.reshape %[[IN]] : (tensor<4xf8E4M3FN>) -> tensor<1x4xf8E4M3FN>
// CHECK-NEXT:    stablehlo.bitcast_convert %[[WORDS]] : (tensor<1x4xf8E4M3FN>) -> tensor<1xi32>

// -----

// A view that is not a bitcast of its buffer is left alone: one that does not
// span it, one with two dynamic dimensions, one of a padded element (an i4
// takes a whole byte), and one between a real and a complex element.
module {
  func.func private @prefix(%in: memref<6xf32>, %out: memref<4xi32>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<6xf32>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<4xi32>
    affine.parallel (%i) = (0) to (4) {
      %v = affine.load %m[%i] : memref<4xi32>
      affine.store %v, %out[%i] : memref<4xi32>
    }
    return
  }
  func.func private @two_dynamic_dims(%in: memref<?x?xf32>, %out: memref<1x1xi64>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<?x?xf32>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?x?xi64>
    affine.parallel (%i) = (0) to (1) {
      %v = affine.load %m[%i, 0] : memref<?x?xi64>
      affine.store %v, %out[%i, 0] : memref<1x1xi64>
    }
    return
  }
  func.func private @padded(%in: memref<4xi4>, %out: memref<4xi8>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<4xi4>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xi8>
    affine.parallel (%i) = (0) to (4) {
      %v = affine.load %m[%i] : memref<?xi8>
      affine.store %v, %out[%i] : memref<4xi8>
    }
    return
  }
  func.func private @real_to_complex(%in: memref<4xf32>, %out: memref<2xcomplex<f32>>) {
    %p = "enzymexla.memref2pointer"(%in) : (memref<4xf32>) -> !llvm.ptr
    %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<2xcomplex<f32>>
    affine.parallel (%i) = (0) to (2) {
      %v = affine.load %m[%i] : memref<2xcomplex<f32>>
      affine.store %v, %out[%i] : memref<2xcomplex<f32>>
    }
    return
  }
}

// CHECK-LABEL: func.func private @prefix(
// CHECK:         "enzymexla.pointer2memref"
// CHECK-LABEL: func.func private @two_dynamic_dims(
// CHECK:         "enzymexla.pointer2memref"
// CHECK-LABEL: func.func private @padded(
// CHECK:         "enzymexla.pointer2memref"
// CHECK-LABEL: func.func private @real_to_complex(
// CHECK:         "enzymexla.pointer2memref"
