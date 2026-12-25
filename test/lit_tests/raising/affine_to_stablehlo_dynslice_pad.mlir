// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file | FileCheck %s

// An affine.load inside a sequential affine.for whose parallel-IV slice window
// runs past the upper bound of the buffer must pad high before dynamic_slice;
// otherwise dynamic_slice clamps the start index inward and shifts active lanes.
#set_high = affine_set<(d0) : (-d0 + 4 >= 0)>
module {
  func.func @high_oob_parallel_window(%f: memref<4x7xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v = affine.if #set_high(%j) -> f64 {
          %a = affine.load %f[%i, %j + 2] : memref<4x7xf64>
          affine.yield %a : f64
        } else {
          %b = affine.load %f[%i, %j] : memref<4x7xf64>
          affine.yield %b : f64
        }
        affine.store %v, %f[%i, %j + 1] : memref<4x7xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @high_oob_parallel_window_raised(
// CHECK: stablehlo.while
// CHECK: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[PAD:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x8xf64>
// CHECK: stablehlo.dynamic_slice %[[PAD]], %{{.+}}, %[[C2]], sizes = [1, 6] : (tensor<4x8xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>

// -----

// A negative parallel-IV start index must pad low and shift the start index to
// 0 so dynamic_slice does not clamp the start index up to 0 and shift lanes.
#set_low = affine_set<(d0) : (d0 - 1 >= 0)>
module {
  func.func @low_oob_parallel_window(%f: memref<4x7xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v = affine.if #set_low(%j) -> f64 {
          %a = affine.load %f[%i, %j - 1] : memref<4x7xf64>
          affine.yield %a : f64
        } else {
          %b = affine.load %f[%i, %j] : memref<4x7xf64>
          affine.yield %b : f64
        }
        affine.store %v, %f[%i, %j] : memref<4x7xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @low_oob_parallel_window_raised(
// CHECK: stablehlo.while
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[PAD:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 1], high = [0, 0], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x8xf64>
// CHECK: stablehlo.dynamic_slice %[[PAD]], %{{.+}}, %[[C0]], sizes = [1, 6] : (tensor<4x8xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>

// -----

// A window extending past both the low and high bounds of the buffer pads on
// both sides.
#set_mid = affine_set<(d0) : (d0 - 1 >= 0, -d0 + 3 >= 0)>
module {
  func.func @both_sides_oob_parallel_window(%f: memref<4x3xf64>, %out: memref<4x6xf64>) {
    %cst = arith.constant 0.0 : f64
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v = affine.if #set_mid(%j) -> f64 {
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
}

// CHECK-LABEL: func.func private @both_sides_oob_parallel_window_raised(
// CHECK: stablehlo.while
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[PAD:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 1], high = [0, 2], interior = [0, 0] : (tensor<4x3xf64>, tensor<f64>) -> tensor<4x6xf64>
// CHECK: stablehlo.dynamic_slice %[[PAD]], %{{.+}}, %[[C0]], sizes = [1, 6] : (tensor<4x6xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>

// -----

// Reversed parallel-IV windows (negative step) that run past either bound pad
// and reverse the sliced window without clamping.
#set_rev_hi = affine_set<(d0) : (d0 - 1 >= 0)>
#set_rev_lo = affine_set<(d0) : (-d0 + 4 >= 0)>
module {
  func.func @reversed_parallel_window(%f: memref<4x7xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v1 = affine.if #set_rev_hi(%j) -> f64 {
          %a = affine.load %f[%i, 7 - %j] : memref<4x7xf64>
          affine.yield %a : f64
        } else {
          %b = affine.load %f[%i, 0] : memref<4x7xf64>
          affine.yield %b : f64
        }
        %v2 = affine.if #set_rev_lo(%j) -> f64 {
          %c = affine.load %f[%i, 4 - %j] : memref<4x7xf64>
          affine.yield %c : f64
        } else {
          %d = affine.load %f[%i, 6] : memref<4x7xf64>
          affine.yield %d : f64
        }
        %s = arith.addf %v1, %v2 : f64
        affine.store %s, %f[%i, %j] : memref<4x7xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @reversed_parallel_window_raised(
// CHECK: stablehlo.while
// CHECK: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[PADH:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x8xf64>
// CHECK: %[[DSH:.+]] = stablehlo.dynamic_slice %[[PADH]], %{{.+}}, %[[C2]], sizes = [1, 6] : (tensor<4x8xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>
// CHECK: stablehlo.reverse %[[DSH]], dims = [1]
// CHECK: stablehlo.compare GE
// CHECK-NEXT: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %{{.+}} = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT: %[[PADL:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 1], high = [0, 0], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x8xf64>
// CHECK-NEXT: %[[DSL:.+]] = stablehlo.dynamic_slice %[[PADL]], %{{.+}}, %[[C0]], sizes = [1, 6] : (tensor<4x8xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>
// CHECK-NEXT: stablehlo.reverse %[[DSL]], dims = [1]

// -----

// Constant out-of-bounds indices on a statically sized dimension alongside a
// dynamic affine.for IV (loop-carried dependence keeps the while loop) are
// padded low/high instead of clamping or crashing.
#set_always_false = affine_set<(d0) : (-d0 - 1 >= 0)>
module {
  func.func @constant_oob_with_dyn_for(%f: memref<4x7xf64>) {
    affine.for %i = 1 to 4 {
      %v = affine.if #set_always_false(%i) -> f64 {
        %a = affine.load %f[%i, -1] : memref<4x7xf64>
        %b = affine.load %f[%i, 7] : memref<4x7xf64>
        %s = arith.addf %a, %b : f64
        affine.yield %s : f64
      } else {
        %c = affine.load %f[%i - 1, 0] : memref<4x7xf64>
        affine.yield %c : f64
      }
      affine.store %v, %f[%i, 0] : memref<4x7xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func private @constant_oob_with_dyn_for_raised(
// CHECK: stablehlo.while
// CHECK: stablehlo.compare GE
// CHECK-NEXT: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %{{.+}} = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT: %[[PADL:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 1], high = [0, 0], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x8xf64>
// CHECK-NEXT: stablehlo.dynamic_slice %[[PADL]], %{{.+}}, %[[C0]], sizes = [1, 1] : (tensor<4x8xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK: %[[C7:.+]] = stablehlo.constant dense<7> : tensor<i64>
// CHECK-NEXT: %{{.+}} = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT: %[[PADH:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x8xf64>
// CHECK-NEXT: stablehlo.dynamic_slice %[[PADH]], %{{.+}}, %[[C7]], sizes = [1, 1] : (tensor<4x8xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>

// -----

// A dynamic operand dimension with a static parallel-IV window emits
// stablehlo.dynamic_pad before dynamic_slice.
#set_dyn = affine_set<(d0) : (-d0 + 4 >= 0)>
module {
  func.func @dynamic_parallel_dim(%f: memref<4x?xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v = affine.if #set_dyn(%j) -> f64 {
          %a = affine.load %f[%i, %j + 2] : memref<4x?xf64>
          affine.yield %a : f64
        } else {
          %b = affine.load %f[%i, %j] : memref<4x?xf64>
          affine.yield %b : f64
        }
        affine.store %v, %f[%i, %j + 1] : memref<4x?xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @dynamic_parallel_dim_raised(
// CHECK: stablehlo.while
// CHECK: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[LOW:.+]] = stablehlo.constant dense<0> : tensor<2xi64>
// CHECK: %[[INT:.+]] = stablehlo.constant dense<0> : tensor<2xi64>
// CHECK: %[[DSZ:.+]] = stablehlo.get_dimension_size %{{.+}}, dim = 1 : (tensor<4x?xf64>) -> tensor<i32>
// CHECK: %[[LIM:.+]] = stablehlo.constant dense<8> : tensor<1xi64>
// CHECK: %[[DIFF:.+]] = stablehlo.subtract %[[LIM]], %{{.+}} : tensor<1xi64>
// CHECK: %[[HI1:.+]] = stablehlo.maximum %[[DIFF]], %{{.+}} : tensor<1xi64>
// CHECK: %[[HI:.+]] = stablehlo.concatenate %{{.+}}, %[[HI1]], dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
// CHECK: %[[DPAD:.+]] = stablehlo.dynamic_pad %{{.+}}, %{{.+}}, %[[LOW]], %[[HI]], %[[INT]] : (tensor<4x?xf64>, tensor<f64>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>) -> tensor<4x?xf64>
// CHECK: stablehlo.dynamic_slice %[[DPAD]], %{{.+}}, %[[C2]], sizes = [1, 6] : (tensor<4x?xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>

// -----

// A negative parallel-IV window on a dynamic dimension emits dynamic_pad with
// constant low padding [0, 1] and high padding max(0, 5 - dimSize).
#set_dyn_low = affine_set<(d0) : (d0 - 1 >= 0)>
module {
  func.func @dynamic_parallel_dim_low_oob(%f: memref<4x?xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v = affine.if #set_dyn_low(%j) -> f64 {
          %a = affine.load %f[%i, %j - 1] : memref<4x?xf64>
          affine.yield %a : f64
        } else {
          %b = affine.load %f[%i, %j] : memref<4x?xf64>
          affine.yield %b : f64
        }
        affine.store %v, %f[%i, %j] : memref<4x?xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @dynamic_parallel_dim_low_oob_raised(
// CHECK: stablehlo.while
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[LOW:.+]] = stablehlo.constant dense<[0, 1]> : tensor<2xi64>
// CHECK: %[[INT:.+]] = stablehlo.constant dense<0> : tensor<2xi64>
// CHECK: %[[DSZ:.+]] = stablehlo.get_dimension_size %{{.+}}, dim = 1 : (tensor<4x?xf64>) -> tensor<i32>
// CHECK: %[[LIM:.+]] = stablehlo.constant dense<5> : tensor<1xi64>
// CHECK: %[[DIFF:.+]] = stablehlo.subtract %[[LIM]], %{{.+}} : tensor<1xi64>
// CHECK: %[[HI1:.+]] = stablehlo.maximum %[[DIFF]], %{{.+}} : tensor<1xi64>
// CHECK: %[[HI:.+]] = stablehlo.concatenate %{{.+}}, %[[HI1]], dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
// CHECK: %[[DPAD:.+]] = stablehlo.dynamic_pad %{{.+}}, %{{.+}}, %[[LOW]], %[[HI]], %[[INT]] : (tensor<4x?xf64>, tensor<f64>, tensor<2xi64>, tensor<2xi64>, tensor<2xi64>) -> tensor<4x?xf64>
// CHECK: stablehlo.dynamic_slice %[[DPAD]], %{{.+}}, %[[C0]], sizes = [1, 6] : (tensor<4x?xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>

// -----

// Static OOB parallel window on dim 1 alongside a dynamic sequential dim 0
// uses static stablehlo.pad (preserving dynamic dim 0) rather than dynamic_pad.
#set_mixed = affine_set<(d0) : (-d0 + 4 >= 0)>
module {
  func.func @static_oob_with_other_dynamic_dim(%f: memref<?x7xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v = affine.if #set_mixed(%j) -> f64 {
          %a = affine.load %f[%i, %j + 2] : memref<?x7xf64>
          affine.yield %a : f64
        } else {
          %b = affine.load %f[%i, %j] : memref<?x7xf64>
          affine.yield %b : f64
        }
        affine.store %v, %f[%i, %j + 1] : memref<?x7xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @static_oob_with_other_dynamic_dim_raised(
// CHECK: stablehlo.while
// CHECK: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[PAD:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<?x7xf64>, tensor<f64>) -> tensor<?x8xf64>
// CHECK: stablehlo.dynamic_slice %[[PAD]], %{{.+}}, %[[C2]], sizes = [1, 6] : (tensor<?x8xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>

// -----

// An entirely negative window (%j - 10 for j in 0..4) pads low by 10 with no
// high padding and slices from 0.
#set_all_neg = affine_set<(d0) : (-d0 - 1 >= 0)>
module {
  func.func @all_negative_window(%f: memref<4x7xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (4) {
        %v = affine.if #set_all_neg(%j) -> f64 {
          %a = affine.load %f[%i, %j - 10] : memref<4x7xf64>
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
}

// CHECK-LABEL: func.func private @all_negative_window_raised(
// CHECK: stablehlo.while
// CHECK: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT: %{{.+}} = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT: %[[PAD:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0, 10], high = [0, 0], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x17xf64>
// CHECK-NEXT: stablehlo.dynamic_slice %[[PAD]], %{{.+}}, %[[C0]], sizes = [1, 4] : (tensor<4x17xf64>, tensor<i64>, tensor<i64>) -> tensor<1x4xf64>

// -----

// An in-bounds parallel-IV window emits no pad.
module {
  func.func @in_bounds_no_pad(%f: memref<4x7xf64>) {
    affine.for %i = 1 to 4 {
      affine.parallel (%j) = (0) to (6) {
        %v = affine.load %f[%i, %j] : memref<4x7xf64>
        affine.store %v, %f[%i, %j + 1] : memref<4x7xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func private @in_bounds_no_pad_raised(
// CHECK: stablehlo.while
// CHECK-NOT: stablehlo.pad
// CHECK-NOT: stablehlo.dynamic_pad
// CHECK: stablehlo.dynamic_slice %{{.+}}, %{{.+}}, %{{.+}}, sizes = [1, 6] : (tensor<4x7xf64>, tensor<i64>, tensor<i64>) -> tensor<1x6xf64>
