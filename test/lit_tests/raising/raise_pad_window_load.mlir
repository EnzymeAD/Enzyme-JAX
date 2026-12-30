// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file | FileCheck %s

// A guarded read of a neighbour, `if (j <= 4) f[i - 1][j + 2]` over the lanes
// j = 0..5 of a row of 7. The lanes read columns 2..7, one past the row: the
// guard keeps lane 5 from reading it, but the raised load slices the row for
// all the lanes at once. dynamic_slice moves a slice that does not fit back
// inside the buffer, so that the slice started at column 1 and every lane read
// the column to the left of its own. Columns 2..6 are sliced instead, and the
// slice is padded by one lane; the guard's select discards what lane 5 reads
// of the padding.

#set = affine_set<(d0) : (-d0 + 4 >= 0)>
func.func @high_window(%f: memref<4x7xf64>) {
  affine.for %i = 1 to 4 {
    affine.parallel (%j) = (0) to (6) {
      %v = affine.if #set(%j) -> f64 {
        %a = affine.load %f[%i - 1, %j + 2] : memref<4x7xf64>
        affine.yield %a : f64
      } else {
        %b = affine.load %f[%i - 1, %j] : memref<4x7xf64>
        affine.yield %b : f64
      }
      affine.store %v, %f[%i, %j] : memref<4x7xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @high_window_raised(
// CHECK: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[S:.+]] = stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %[[C2]], sizes = [1, 5] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x5xf64>
// CHECK: stablehlo.pad %[[S]], %{{.+}}, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<1x5xf64>, tensor<f64>) -> tensor<1x6xf64>
// The other branch reads columns 0..5, which are all there.
// CHECK: stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %{{.+}}, sizes = [1, 6] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>
// CHECK-NOT: stablehlo.pad

// -----

// The same on the other side: the lanes read columns -1..4. Columns 0..4 are
// sliced, and the slice is padded by one lane on the left.

#set = affine_set<(d0) : (d0 - 1 >= 0)>
func.func @low_window(%f: memref<4x7xf64>) {
  affine.for %i = 1 to 4 {
    affine.parallel (%j) = (0) to (6) {
      %v = affine.if #set(%j) -> f64 {
        %a = affine.load %f[%i - 1, %j - 1] : memref<4x7xf64>
        affine.yield %a : f64
      } else {
        %b = affine.load %f[%i - 1, %j] : memref<4x7xf64>
        affine.yield %b : f64
      }
      affine.store %v, %f[%i, %j] : memref<4x7xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @low_window_raised(
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[S:.+]] = stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %[[C0]], sizes = [1, 5] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x5xf64>
// CHECK: stablehlo.pad %[[S]], %{{.+}}, low = [0, 1], high = [0, 0], interior = [0, 0] : (tensor<1x5xf64>, tensor<f64>) -> tensor<1x6xf64>

// -----

// Six lanes read columns -1..4 of a row of 3: the row is padded on both sides.

#set = affine_set<(d0) : (d0 - 1 >= 0, -d0 + 3 >= 0)>
func.func @both_sides(%f: memref<4x3xf64>, %out: memref<4x6xf64>) {
  %cst = arith.constant 0.0 : f64
  affine.for %i = 1 to 4 {
    affine.parallel (%j) = (0) to (6) {
      %v = affine.if #set(%j) -> f64 {
        %a = affine.load %f[%i, %j - 1] : memref<4x3xf64>
        affine.yield %a : f64
      } else {
        affine.yield %cst : f64
      }
      affine.store %v, %out[%i, %j] : memref<4x6xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @both_sides_raised(
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[S:.+]] = stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %[[C0]], sizes = [1, 3] : (tensor<4x3xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK: stablehlo.pad %[[S]], %{{.+}}, low = [0, 1], high = [0, 2], interior = [0, 0] : (tensor<1x3xf64>, tensor<f64>) -> tensor<1x6xf64>

// -----

// Lane j reads column 7 - j: the range is columns 2..7, read from its end.
// What is padded is the high end of the range, ahead of reversing it.

#set = affine_set<(d0) : (d0 - 1 >= 0)>
func.func @reversed_window(%f: memref<4x7xf64>) {
  affine.for %i = 1 to 4 {
    affine.parallel (%j) = (0) to (6) {
      %v = affine.if #set(%j) -> f64 {
        %a = affine.load %f[%i - 1, -%j + 7] : memref<4x7xf64>
        affine.yield %a : f64
      } else {
        %b = affine.load %f[%i - 1, 0] : memref<4x7xf64>
        affine.yield %b : f64
      }
      affine.store %v, %f[%i, %j] : memref<4x7xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @reversed_window_raised(
// CHECK: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[S:.+]] = stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %[[C2]], sizes = [1, 5] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x5xf64>
// CHECK: %[[P:.+]] = stablehlo.pad %[[S]], %{{.+}}, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<1x5xf64>, tensor<f64>) -> tensor<1x6xf64>
// CHECK-NEXT: stablehlo.reverse %[[P]], dims = [1]

// -----

// A loop raised with all its iterations at once, each a lane. Every start is
// constant here, so that the slice is a static one, and one that started at -1
// was an operation the verifier turned down.

#set = affine_set<(d0) : (d0 - 1 >= 0)>
func.func @lockstep_low_window(%m: memref<6xf64>, %out: memref<6xf64>) {
  affine.for %i = 0 to 5 {
    %v = affine.if #set(%i) -> f64 {
      %a = affine.load %m[%i - 1] : memref<6xf64>
      affine.yield %a : f64
    } else {
      %b = affine.load %m[%i] : memref<6xf64>
      affine.yield %b : f64
    }
    affine.store %v, %out[%i] : memref<6xf64>
  }
  return
}

// CHECK-LABEL: func.func private @lockstep_low_window_raised(
// CHECK: %[[S:.+]] = stablehlo.slice %arg0 [0:4] : (tensor<6xf64>) -> tensor<4xf64>
// CHECK: stablehlo.pad %[[S]], %{{.+}}, low = [1], high = [0], interior = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<5xf64>

// -----

// A constant index outside the buffer, under a guard that never holds: a
// range of one lane, with nothing of it inside the buffer.

#set = affine_set<(d0) : (d0 - 6 >= 0)>
func.func @constant_index(%f: memref<4x6xf64>, %out: memref<6xf64>) {
  affine.for %i = 0 to 5 {
    %v = affine.if #set(%i) -> f64 {
      %a = affine.load %f[-1, %i] : memref<4x6xf64>
      affine.yield %a : f64
    } else {
      %b = affine.load %f[0, %i] : memref<4x6xf64>
      affine.yield %b : f64
    }
    affine.store %v, %out[%i] : memref<6xf64>
  }
  return
}

// CHECK-LABEL: func.func private @constant_index_raised(
// CHECK: %[[S:.+]] = stablehlo.slice %arg0 [0:0, 0:5] : (tensor<4x6xf64>) -> tensor<0x5xf64>
// CHECK: stablehlo.pad %[[S]], %{{.+}}, low = [1, 0], high = [0, 0], interior = [0, 0] : (tensor<0x5xf64>, tensor<f64>) -> tensor<1x5xf64>

// -----

// Ranges that lie outside the buffer altogether, columns -10..-5 and 10..15:
// nothing is sliced, and all the lanes are padding.

#set = affine_set<(d0) : (-d0 - 1 >= 0)>
func.func @outside_windows(%f: memref<4x7xf64>) {
  affine.for %i = 1 to 4 {
    affine.parallel (%j) = (0) to (6) {
      %v = affine.if #set(%j) -> f64 {
        %a = affine.load %f[%i - 1, %j - 10] : memref<4x7xf64>
        %b = affine.load %f[%i - 1, %j + 10] : memref<4x7xf64>
        %s = arith.addf %a, %b : f64
        affine.yield %s : f64
      } else {
        %c = affine.load %f[%i - 1, %j] : memref<4x7xf64>
        affine.yield %c : f64
      }
      affine.store %v, %f[%i, %j] : memref<4x7xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @outside_windows_raised(
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[S0:.+]] = stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %[[C0]], sizes = [1, 0] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x0xf64>
// CHECK: stablehlo.pad %[[S0]], %{{.+}}, low = [0, 6], high = [0, 0], interior = [0, 0] : (tensor<1x0xf64>, tensor<f64>) -> tensor<1x6xf64>
// CHECK: %[[C7:.+]] = stablehlo.constant dense<7> : tensor<i64>
// CHECK: %[[S1:.+]] = stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %[[C7]], sizes = [1, 0] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x0xf64>
// CHECK: stablehlo.pad %[[S1]], %{{.+}}, low = [0, 0], high = [0, 6], interior = [0, 0] : (tensor<1x0xf64>, tensor<f64>) -> tensor<1x6xf64>

// -----

// The lanes read columns 1..6, which are all there: nothing is padded.

func.func @inside_window(%f: memref<4x7xf64>) {
  affine.for %i = 1 to 4 {
    affine.parallel (%j) = (0) to (6) {
      %a = affine.load %f[%i - 1, %j + 1] : memref<4x7xf64>
      affine.store %a, %f[%i, %j] : memref<4x7xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func private @inside_window_raised(
// CHECK-NOT: stablehlo.pad
// CHECK: stablehlo.dynamic_slice %iterArg_2, %{{.+}}, %{{.+}}, sizes = [1, 6] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>
// CHECK-NOT: stablehlo.pad
