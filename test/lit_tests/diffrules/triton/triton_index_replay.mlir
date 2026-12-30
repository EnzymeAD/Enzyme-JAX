// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=flattened noalias-args=0" | FileCheck %s --implicit-check-not=memref
// RUN: sed 's/%%mask, %%zero :/%%mask, %%zero {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flattened noalias-args=0" | FileCheck %s --check-prefix=VOLATILE
// RUN: sed 's/arith.index_castui %%rev/arith.index_castui %%j/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flattened noalias-args=0" | FileCheck %s --check-prefix=WRONG
// RUN: sed 's/arith.remsi %%i, %%width/arith.remsi %%i, %%seed/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flattened noalias-args=0" | FileCheck %s --check-prefix=CARRY
// RUN: sed 's/%%start = tt.splat %%pixel/%%valid_start = arith.cmpi slt, %%pixel, %%n : i32\n    %%clamped = arith.select %%valid_start, %%pixel, %%c0 : i32\n    %%start = tt.splat %%clamped/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flattened noalias-args=0" | FileCheck %s --check-prefix=CLAMP --implicit-check-not=memref

// Clamped convolution offsets reuse a comparison in an integer select.
// CLAMP-LABEL: tt.func @flattened(
// CLAMP: scf.for
// CLAMP: arith.cmpi slt
// CLAMP: arith.select {{.*}} : i32
// CLAMP: tt.splat
// CLAMP: tt.load

// The tap loop uses runtime division and remainder in the offset, mask
// and immutable load. Replay the scalar and tensor entries using the
// reversed induction value.
// CHECK-LABEL: tt.func @flattened(
// CHECK: scf.for %[[J:.*]] = {{.*}} iter_args
// CHECK: %[[I:.*]] = arith.subi {{.*}}, %[[J]]
// CHECK-DAG: arith.divsi %[[I]], %arg1
// CHECK-DAG: arith.remsi %[[I]], %arg1
// CHECK: arith.cmpi slt
// CHECK: tt.load
// CHECK: arith.select
// CHECK: tt.return
// VOLATILE-LABEL: tt.func @flattened(
// VOLATILE-NOT: memref<6xtensor<4xi
// VOLATILE: memref.alloc() : memref<6xtensor<4xf32>>
// VOLATILE: tt.load
// VOLATILE: memref.load
// WRONG-LABEL: tt.func @flattened(
// WRONG-COUNT-4: memref.alloc
// WRONG-COUNT-4: memref.load
// CARRY-LABEL: tt.func @flattened(
// CARRY-COUNT-4: memref.alloc
// CARRY-COUNT-4: memref.load
tt.func @flattened(%p: !tt.ptr<f32>, %width: i32, %n: i32) -> tensor<4xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c5 = arith.constant 5 : i32
  %c6 = arith.constant 6 : i32
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %limit = tt.splat %n : i32 -> tensor<4xi32>
  %base = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %starts = memref.alloc() : memref<6xi32>
  %addresses = memref.alloc() : memref<6xtensor<4xi32>>
  %masks = memref.alloc() : memref<6xtensor<4xi1>>
  %values = memref.alloc() : memref<6xtensor<4xf32>>
  %last = scf.for %i = %c0 to %c6 step %c1 iter_args(%seed = %width) -> (i32) : i32 {
    %slot = arith.index_castui %i : i32 to index
    %row = arith.divsi %i, %width : i32
    %col = arith.remsi %i, %width : i32
    %head = arith.muli %row, %n : i32
    %pixel = arith.addi %head, %col : i32
    %start = tt.splat %pixel : i32 -> tensor<4xi32>
    %offset = arith.addi %start, %lane : tensor<4xi32>
    %mask = arith.cmpi slt, %offset, %limit : tensor<4xi32>
    %ptr = tt.addptr %base, %offset : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %ptr, %mask, %zero : tensor<4x!tt.ptr<f32>>
    memref.store %pixel, %starts[%slot] : memref<6xi32>
    memref.store %offset, %addresses[%slot] : memref<6xtensor<4xi32>>
    memref.store %mask, %masks[%slot] : memref<6xtensor<4xi1>>
    memref.store %x, %values[%slot] : memref<6xtensor<4xf32>>
    %next = arith.addi %seed, %c1 : i32
    scf.yield %next : i32
  }
  %out = scf.for %j = %c0 to %c6 step %c1 iter_args(%acc = %zero) -> (tensor<4xf32>) : i32 {
    %rev = arith.subi %c5, %j : i32
    %slot = arith.index_castui %rev : i32 to index
    %base_i = memref.load %starts[%slot] : memref<6xi32>
    %off = memref.load %addresses[%slot] : memref<6xtensor<4xi32>>
    %valid = memref.load %masks[%slot] : memref<6xtensor<4xi1>>
    %val = memref.load %values[%slot] : memref<6xtensor<4xf32>>
    %base_t = tt.splat %base_i : i32 -> tensor<4xi32>
    %sum = arith.addi %off, %base_t : tensor<4xi32>
    %z = arith.sitofp %sum : tensor<4xi32> to tensor<4xf32>
    %v = arith.select %valid, %val, %z : tensor<4xi1>, tensor<4xf32>
    %next = arith.addf %acc, %v : tensor<4xf32>
    scf.yield %next : tensor<4xf32>
  }
  memref.dealloc %starts : memref<6xi32>
  memref.dealloc %addresses : memref<6xtensor<4xi32>>
  memref.dealloc %masks : memref<6xtensor<4xi1>>
  memref.dealloc %values : memref<6xtensor<4xf32>>
  tt.return %out : tensor<4xf32>
}
