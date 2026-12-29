// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles cache-primal-exp=true" | FileCheck %s
// RUN: sed 's/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles cache-primal-exp=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tiles tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%sum, %%back/%%saved, %%back/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/math.exp %%input :/math.exp %%input fastmath<fast> :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%cache\[%%read\]/%%cache[%%wrong]/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/f32/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=tiles cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP

// Slots follow the strided loop iteration number, including the tail.
// CHECK-LABEL: tt.func @tiles(
// CHECK: scf.for
// CHECK: %[[E:.+]] = math.exp
// CHECK-NEXT: memref.store %[[E]],
// CHECK: scf.for
// CHECK: %[[V:.+]] = memref.load
// CHECK-NOT: math.exp
// CHECK: arith.addf {{.*}}, %[[V]]
// CHECK-NOT: math.exp
// CHECK: tt.return
// KEEP-LABEL: tt.func @tiles(
// KEEP: scf.for
// KEEP: memref.store
// KEEP: math.exp
// KEEP: scf.for
// KEEP: %[[V:.+]] = memref.load
// KEEP: math.exp %[[V]]
tt.func @tiles(%start: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %n = arith.constant 65 : i32
  %step = arith.constant 32 : i32
  %zero = arith.constant 0 : i32
  %last = arith.constant 2 : i32
  %cache = memref.alloc() : memref<3xtensor<4x8xf32>>
  %f = scf.for %i = %zero to %n step %step iter_args(%input = %start) -> tensor<4x8xf32> : i32 {
    %t = arith.divui %i, %step : i32
    %write = arith.index_castui %t : i32 to index
    memref.store %input, %cache[%write] : memref<3xtensor<4x8xf32>>
    %value = math.exp %input : tensor<4x8xf32>
    scf.yield %value : tensor<4x8xf32>
  }
  %r = scf.for %j = %zero to %n step %step iter_args(%sum = %f) -> tensor<4x8xf32> : i32 {
    %t = arith.divui %j, %step : i32
    %offset = arith.subi %last, %t : i32
    %read = arith.index_castui %offset : i32 to index
    %wrong = arith.index_castui %t : i32 to index
    %saved = memref.load %cache[%read] : memref<3xtensor<4x8xf32>>
    %back = math.exp %saved fastmath<fast> : tensor<4x8xf32>
    %next = arith.addf %sum, %back : tensor<4x8xf32>
    scf.yield %next : tensor<4x8xf32>
  }
  memref.dealloc %cache : memref<3xtensor<4x8xf32>>
  tt.return %r : tensor<4x8xf32>
}
