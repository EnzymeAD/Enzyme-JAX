// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=xyz gradient-args=0 gradient-grid=8,1,1 zeroed-args=0 cuda-atomic-add=true" | sed -n "/@xyz(/,/tt.return/p" | FileCheck %s --implicit-check-not=tt.atomic_rmw --implicit-check-not=tt.load --implicit-check-not=tt.elementwise_inline_asm
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=xyz gradient-args=0 gradient-grid=8,2,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=xyz gradient-args=0 gradient-grid=8,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=xyz gradient-args=0 gradient-grid=8,1,1 zeroed-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/dense<2>/dense<3>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=xyz gradient-args=0 gradient-grid=8,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=revisit gradient-args=0 gradient-grid=1,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=REVISIT
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=overflow gradient-args=0 gradient-grid=1,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=OVERFLOW

// EquiTriton writes one interleaved XYZ triple per lane. Only exact
// zeros change sign. The tail mask must survive all three stores.
// CHECK-LABEL: tt.func @xyz(
// CHECK-DAG: %[[NEG:.*]] = arith.constant dense<-9223372036854775808> : tensor<4xi64>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK: %[[BITS:.*]] = tt.bitcast %arg1
// CHECK: %[[CMP:.*]] = arith.cmpi eq, %[[BITS]], %[[NEG]]
// CHECK: %[[X:.*]] = arith.select %[[CMP]], %[[ZERO]], %arg1
// CHECK: tt.store %{{.*}}, %[[X]], %arg4
// CHECK: tt.store %{{.*}}, %{{.*}}, %arg4
// CHECK: tt.store %{{.*}}, %{{.*}}, %arg4
// CHECK: tt.return
// KEEP-LABEL: tt.func @xyz(
// KEEP-COUNT-3: tt.atomic_rmw
// KEEP: tt.return
tt.func @xyz(%dst: !tt.ptr<f64>, %x: tensor<4xf64>, %y: tensor<4xf64>, %z: tensor<4xf64>, %tail: tensor<4xi1>) {
  %c12 = arith.constant 12 : i32
  %one = arith.constant dense<1> : tensor<4xi32>
  %two = arith.constant dense<2> : tensor<4xi32>
  %three = arith.constant dense<3> : tensor<4xi32>
  %pid = tt.get_program_id x : i32
  %offset = arith.muli %pid, %c12 : i32
  %base = tt.addptr %dst, %offset : !tt.ptr<f64>, i32
  %ptr = tt.splat %base : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %idx = arith.muli %i, %three : tensor<4xi32>
  %px = tt.addptr %ptr, %idx : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
  %py = tt.addptr %px, %one : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
  %pz = tt.addptr %px, %two : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %px, %x, %tail : (tensor<4x!tt.ptr<f64>>, tensor<4xf64>, tensor<4xi1>) -> tensor<4xf64>
  %b = tt.atomic_rmw fadd, relaxed, gpu, %py, %y, %tail : (tensor<4x!tt.ptr<f64>>, tensor<4xf64>, tensor<4xi1>) -> tensor<4xf64>
  %c = tt.atomic_rmw fadd, relaxed, gpu, %pz, %z, %tail : (tensor<4x!tt.ptr<f64>>, tensor<4xf64>, tensor<4xi1>) -> tensor<4xf64>
  tt.return
}

// A second loop would have to read the first loop's contribution.
// REVISIT-LABEL: tt.func @revisit(
// REVISIT-COUNT-2: tt.atomic_rmw
// REVISIT: tt.return
tt.func @revisit(%dst: !tt.ptr<f64>, %x: tensor<4xf64>) {
  %c0 = arith.constant 0 : i32
  %c4 = arith.constant 4 : i32
  %c8 = arith.constant 8 : i32
  %p = tt.splat %dst : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
  %i = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %px = tt.addptr %p, %i : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
  scf.for %k = %c0 to %c8 step %c4 : i32 {
    %v = tt.splat %k : i32 -> tensor<4xi32>
    %ptr = tt.addptr %px, %v : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %x : (tensor<4x!tt.ptr<f64>>, tensor<4xf64>) -> tensor<4xf64>
  }
  scf.for %k = %c0 to %c8 step %c4 : i32 {
    %v = tt.splat %k : i32 -> tensor<4xi32>
    %ptr = tt.addptr %px, %v : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %x : (tensor<4x!tt.ptr<f64>>, tensor<4xf64>) -> tensor<4xf64>
  }
  tt.return
}

// An element index of 2^60 fits if scaled by four bytes, not eight.
// OVERFLOW-LABEL: tt.func @overflow(
// OVERFLOW: tt.atomic_rmw
tt.func @overflow(%dst: !tt.ptr<f64>, %x: f64) {
  %off = arith.constant 1152921504606846976 : i64
  %p = tt.addptr %dst, %off : !tt.ptr<f64>, i64
  %a = tt.atomic_rmw fadd, relaxed, gpu, %p, %x : (!tt.ptr<f64>, f64) -> f64
  tt.return
}
