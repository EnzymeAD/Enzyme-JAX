// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo="prefer_while_raising=false" --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo="prefer_while_raising=false raise_tridiagonal_solve=false" --split-input-file | FileCheck %s --check-prefix=DISABLED

// A Thomas sweep over 8 levels of 4x4 columns, as Oceananigans writes it: the
// back substitution carries the solution of the level above, and the
// elimination keeps the right-hand side where the pivot is nearly zero.
func.func private @thomas(%phi: memref<8x4x4xf32>, %a: memref<8x4x4xf32>, %b: memref<8x4x4xf32>, %c: memref<8x4x4xf32>, %f: memref<8x4x4xf32>, %t: memref<8x4x4xf32>) {
  %eps = arith.constant 1.1920929E-6 : f32
  affine.parallel (%j, %i) = (0, 0) to (4, 4) {
    %b0 = affine.load %b[0, %j, %i] : memref<8x4x4xf32>
    %f0 = affine.load %f[0, %j, %i] : memref<8x4x4xf32>
    %x0 = arith.divf %f0, %b0 : f32
    affine.store %x0, %phi[0, %j, %i] : memref<8x4x4xf32>
    %r:2 = affine.for %n = 0 to 7 iter_args(%beta = %b0, %x = %x0) -> (f32, f32) {
      %am = affine.load %a[%n, %j, %i] : memref<8x4x4xf32>
      %cm = affine.load %c[%n, %j, %i] : memref<8x4x4xf32>
      %bk = affine.load %b[%n + 1, %j, %i] : memref<8x4x4xf32>
      %fk = affine.load %f[%n + 1, %j, %i] : memref<8x4x4xf32>
      %tk = arith.divf %cm, %beta : f32
      affine.store %tk, %t[%n + 1, %j, %i] : memref<8x4x4xf32>
      %m = arith.mulf %am, %tk : f32
      %beta1 = arith.subf %bk, %m : f32
      %abs = math.absf %beta1 : f32
      %dd = arith.cmpf ogt, %abs, %eps : f32
      %p = arith.mulf %am, %x : f32
      %num = arith.subf %fk, %p : f32
      %xs = arith.divf %num, %beta1 : f32
      %x1 = arith.select %dd, %xs, %fk : f32
      affine.store %x1, %phi[%n + 1, %j, %i] : memref<8x4x4xf32>
      affine.yield %beta1, %x1 : f32, f32
    }
    %s = affine.for %m = 0 to 7 iter_args(%y = %r#1) -> (f32) {
      %cur = affine.load %phi[-%m + 6, %j, %i] : memref<8x4x4xf32>
      %tn = affine.load %t[-%m + 7, %j, %i] : memref<8x4x4xf32>
      %q = arith.mulf %tn, %y : f32
      %y1 = arith.subf %cur, %q : f32
      affine.store %y1, %phi[-%m + 6, %j, %i] : memref<8x4x4xf32>
      affine.yield %y1 : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @thomas_raised(
// Unmasked, a non-finite row spreads in the sweep as in the solve.
// CHECK-NOT:     stablehlo.is_finite
// CHECK:         enzymexla.linalg.tridiagonal_solve %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : (tensor<4x4x8xf32>, tensor<4x4x8xf32>, tensor<4x4x8xf32>, tensor<4x4x8x1xf32>) -> (tensor<4x4x8x1xf32>, tensor<4x4xi32>)
// The ratios the sweep stores come from a loop over the pivots.
// CHECK:         stablehlo.while
// CHECK-NOT:     stablehlo.while
// CHECK:         return

// DISABLED-NOT:  enzymexla.linalg.tridiagonal_solve

// -----

// The same sweep with the off-diagonal products masked where the
// off-diagonal is zero, as Julia lowers `x * y * (x != 0)`.
func.func private @thomas_masked(%phi: memref<8x4x4xf64>, %a: memref<8x4x4xf64>, %b: memref<8x4x4xf64>, %c: memref<8x4x4xf64>, %f: memref<8x4x4xf64>, %t: memref<8x4x4xf64>) {
  %zero = arith.constant 0.000000e+00 : f64
  affine.parallel (%j, %i) = (0, 0) to (4, 4) {
    %b0 = affine.load %b[0, %j, %i] : memref<8x4x4xf64>
    %f0 = affine.load %f[0, %j, %i] : memref<8x4x4xf64>
    %x0 = arith.divf %f0, %b0 : f64
    affine.store %x0, %phi[0, %j, %i] : memref<8x4x4xf64>
    %r:2 = affine.for %n = 0 to 7 iter_args(%beta = %b0, %x = %x0) -> (f64, f64) {
      %am = affine.load %a[%n, %j, %i] : memref<8x4x4xf64>
      %cm = affine.load %c[%n, %j, %i] : memref<8x4x4xf64>
      %bk = affine.load %b[%n + 1, %j, %i] : memref<8x4x4xf64>
      %fk = affine.load %f[%n + 1, %j, %i] : memref<8x4x4xf64>
      %nz = arith.cmpf une, %am, %zero : f64
      %tk = arith.divf %cm, %beta : f64
      affine.store %tk, %t[%n + 1, %j, %i] : memref<8x4x4xf64>
      %m = arith.mulf %am, %tk : f64
      %ms = math.copysign %zero, %m : f64
      %mm = arith.select %nz, %m, %ms : f64
      %beta1 = arith.subf %bk, %mm : f64
      %p = arith.mulf %am, %x : f64
      %ps = math.copysign %zero, %p : f64
      %pm = arith.select %nz, %p, %ps : f64
      %num = arith.subf %fk, %pm : f64
      %x1 = arith.divf %num, %beta1 : f64
      affine.store %x1, %phi[%n + 1, %j, %i] : memref<8x4x4xf64>
      affine.yield %beta1, %x1 : f64, f64
    }
    %s = affine.for %m = 0 to 7 iter_args(%y = %r#1) -> (f64) {
      %cur = affine.load %phi[-%m + 6, %j, %i] : memref<8x4x4xf64>
      %tn = affine.load %t[-%m + 7, %j, %i] : memref<8x4x4xf64>
      %nz = arith.cmpf une, %tn, %zero : f64
      %q = arith.mulf %tn, %y : f64
      %qs = math.copysign %zero, %q : f64
      %qm = arith.select %nz, %q, %qs : f64
      %y1 = arith.subf %cur, %qm : f64
      affine.store %y1, %phi[-%m + 6, %j, %i] : memref<8x4x4xf64>
      affine.yield %y1 : f64
    }
  }
  return
}

// CHECK-LABEL: func.func private @thomas_masked_raised(
// Masked, rows decoupled from both neighbours with a non-finite diagonal or
// right-hand side are solved as 1 * x = 0.
// CHECK:         stablehlo.is_finite
// CHECK:         stablehlo.is_finite
// CHECK:         enzymexla.linalg.tridiagonal_solve {{.+}} -> (tensor<4x4x8x1xf64>, tensor<4x4xi32>)

// -----

// The back substitution masks its product on the solution rather than the
// ratio, which does not stop a non-finite ratio, so inactive rows get no
// special case.
func.func private @thomas_masked_on_solution(%phi: memref<8x4x4xf64>, %a: memref<8x4x4xf64>, %b: memref<8x4x4xf64>, %c: memref<8x4x4xf64>, %f: memref<8x4x4xf64>, %t: memref<8x4x4xf64>) {
  %zero = arith.constant 0.000000e+00 : f64
  affine.parallel (%j, %i) = (0, 0) to (4, 4) {
    %b0 = affine.load %b[0, %j, %i] : memref<8x4x4xf64>
    %f0 = affine.load %f[0, %j, %i] : memref<8x4x4xf64>
    %x0 = arith.divf %f0, %b0 : f64
    affine.store %x0, %phi[0, %j, %i] : memref<8x4x4xf64>
    %r:2 = affine.for %n = 0 to 7 iter_args(%beta = %b0, %x = %x0) -> (f64, f64) {
      %am = affine.load %a[%n, %j, %i] : memref<8x4x4xf64>
      %cm = affine.load %c[%n, %j, %i] : memref<8x4x4xf64>
      %bk = affine.load %b[%n + 1, %j, %i] : memref<8x4x4xf64>
      %fk = affine.load %f[%n + 1, %j, %i] : memref<8x4x4xf64>
      %nz = arith.cmpf une, %am, %zero : f64
      %tk = arith.divf %cm, %beta : f64
      affine.store %tk, %t[%n + 1, %j, %i] : memref<8x4x4xf64>
      %m = arith.mulf %am, %tk : f64
      %ms = math.copysign %zero, %m : f64
      %mm = arith.select %nz, %m, %ms : f64
      %beta1 = arith.subf %bk, %mm : f64
      %p = arith.mulf %am, %x : f64
      %ps = math.copysign %zero, %p : f64
      %pm = arith.select %nz, %p, %ps : f64
      %num = arith.subf %fk, %pm : f64
      %x1 = arith.divf %num, %beta1 : f64
      affine.store %x1, %phi[%n + 1, %j, %i] : memref<8x4x4xf64>
      affine.yield %beta1, %x1 : f64, f64
    }
    %s = affine.for %m = 0 to 7 iter_args(%y = %r#1) -> (f64) {
      %cur = affine.load %phi[-%m + 6, %j, %i] : memref<8x4x4xf64>
      %tn = affine.load %t[-%m + 7, %j, %i] : memref<8x4x4xf64>
      %nz = arith.cmpf une, %y, %zero : f64
      %q = arith.mulf %tn, %y : f64
      %qs = math.copysign %zero, %q : f64
      %qm = arith.select %nz, %q, %qs : f64
      %y1 = arith.subf %cur, %qm : f64
      affine.store %y1, %phi[-%m + 6, %j, %i] : memref<8x4x4xf64>
      affine.yield %y1 : f64
    }
  }
  return
}

// CHECK-LABEL: func.func private @thomas_masked_on_solution_raised(
// CHECK-NOT:     stablehlo.is_finite
// CHECK:         enzymexla.linalg.tridiagonal_solve {{.+}} -> (tensor<4x4x8x1xf64>, tensor<4x4xi32>)

// -----

// Not a sweep: the back substitution reads the ratio of its own level rather
// than the level above, so the loops raise as they would without the option.
func.func private @not_thomas(%phi: memref<8x4x4xf32>, %a: memref<8x4x4xf32>, %b: memref<8x4x4xf32>, %c: memref<8x4x4xf32>, %f: memref<8x4x4xf32>, %t: memref<8x4x4xf32>) {
  affine.parallel (%j, %i) = (0, 0) to (4, 4) {
    %b0 = affine.load %b[0, %j, %i] : memref<8x4x4xf32>
    %f0 = affine.load %f[0, %j, %i] : memref<8x4x4xf32>
    %x0 = arith.divf %f0, %b0 : f32
    affine.store %x0, %phi[0, %j, %i] : memref<8x4x4xf32>
    %r:2 = affine.for %n = 0 to 7 iter_args(%beta = %b0, %x = %x0) -> (f32, f32) {
      %am = affine.load %a[%n, %j, %i] : memref<8x4x4xf32>
      %cm = affine.load %c[%n, %j, %i] : memref<8x4x4xf32>
      %bk = affine.load %b[%n + 1, %j, %i] : memref<8x4x4xf32>
      %fk = affine.load %f[%n + 1, %j, %i] : memref<8x4x4xf32>
      %tk = arith.divf %cm, %beta : f32
      affine.store %tk, %t[%n + 1, %j, %i] : memref<8x4x4xf32>
      %m = arith.mulf %am, %tk : f32
      %beta1 = arith.subf %bk, %m : f32
      %p = arith.mulf %am, %x : f32
      %num = arith.subf %fk, %p : f32
      %x1 = arith.divf %num, %beta1 : f32
      affine.store %x1, %phi[%n + 1, %j, %i] : memref<8x4x4xf32>
      affine.yield %beta1, %x1 : f32, f32
    }
    %s = affine.for %m = 0 to 7 iter_args(%y = %r#1) -> (f32) {
      %cur = affine.load %phi[-%m + 6, %j, %i] : memref<8x4x4xf32>
      %tn = affine.load %t[-%m + 6, %j, %i] : memref<8x4x4xf32>
      %q = arith.mulf %tn, %y : f32
      %y1 = arith.subf %cur, %q : f32
      affine.store %y1, %phi[-%m + 6, %j, %i] : memref<8x4x4xf32>
      affine.yield %y1 : f32
    }
  }
  return
}

// CHECK-LABEL: func.func private @not_thomas_raised(
// CHECK-NOT:     enzymexla.linalg.tridiagonal_solve
// CHECK:         return
