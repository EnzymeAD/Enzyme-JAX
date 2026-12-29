// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s
// RUN: sed 's/f32/f64/g; s/0xFF800000/0xFFF0000000000000/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=recurrence tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%b\[%%read\]/%%b[%%other]/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%a = memref.alloc(%%length)/%%different = arith.index_castui %%end : i32 to index\n  %%a = memref.alloc(%%different)/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%out, %%state/%%out, %%left/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/exp %%dy :/exp %%dy fastmath<fast> :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/andi %%lx/ori %%lx/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%a\[%%write\]/%%a[%%zero]/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=recurrence cache-primal-exp=true" | FileCheck %s --check-prefix=KEEP

// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="cache-primal-exp=true" 2>&1 | FileCheck %s --check-prefix=NONAME
// NONAME: cache-primal-exp requires a function name

// The two forward operands are absent together only on an empty lane.
// Encode that condition in one slot. Even the empty path sees the original
// exponential results in reverse. No extra array or recomputation.
// CHECK-LABEL: tt.func @recurrence(
// CHECK: %[[INF:.+]] = arith.constant dense<0xFF{{.*}}>
// CHECK: %[[A:.+]] = memref.alloc(
// CHECK: %[[B:.+]] = memref.alloc(
// CHECK-NOT: memref.alloc
// CHECK: scf.for
// CHECK: %[[PX:.+]] = math.exp
// CHECK: %[[PY:.+]] = math.exp
// CHECK: %[[EMPTY:.+]] = arith.andi
// CHECK: %[[CACHE:.+]] = arith.select %[[EMPTY]], %[[INF]], %[[PX]]
// CHECK: memref.store %[[CACHE]], %[[A]][
// CHECK: memref.store %[[PY]], %[[B]][
// CHECK: scf.for
// CHECK: %[[L:.+]] = memref.load %[[A]][
// CHECK: %[[R:.+]] = memref.load %[[B]][
// CHECK: %[[FLAG:.+]] = arith.cmpf oeq, %[[L]], %[[INF]]
// CHECK: %[[D:.+]] = arith.select %[[FLAG]], %[[R]], %[[L]]
// CHECK-NOT: math.exp
// CHECK: arith.addf %[[D]], %[[R]]
// CHECK: arith.select %[[FLAG]]
// CHECK-NOT: math.exp
// CHECK: tt.return
// KEEP-LABEL: tt.func @recurrence(
// KEEP: scf.for
// KEEP: scf.for
// KEEP: arith.maxnumf
// KEEP: math.exp
// KEEP: math.exp
// KEEP: tt.return
tt.func @recurrence(%n: i32, %start: tensor<32xf32>, %bias: tensor<32xf32>) -> tensor<32xf32> {
  %inf = arith.constant dense<0xFF800000> : tensor<32xf32>
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %zero = arith.constant 0 : index
  %end = arith.maxsi %n, %one : i32
  %size = arith.subi %end, %one : i32
  %length = arith.index_castui %size : i32 to index
  %a = memref.alloc(%length) : memref<?xtensor<32xf32>>
  %b = memref.alloc(%length) : memref<?xtensor<32xf32>>
  %fwd = scf.for %i = %one to %n step %one iter_args(%x = %start) -> tensor<32xf32> : i32 {
    %pos = arith.subi %i, %one : i32
    %write = arith.index_castui %pos : i32 to index
    %y = arith.addf %x, %bias : tensor<32xf32>
    memref.store %x, %a[%write] : memref<?xtensor<32xf32>>
    memref.store %y, %b[%write] : memref<?xtensor<32xf32>>
    %m = arith.maxnumf %x, %y : tensor<32xf32>
    %dx = arith.subf %x, %m : tensor<32xf32>
    %ex = math.exp %dx : tensor<32xf32>
    %dy = arith.subf %y, %m : tensor<32xf32>
    %ey = math.exp %dy : tensor<32xf32>
    %z = arith.addf %ex, %ey : tensor<32xf32>
    %ax = arith.cmpf oeq, %x, %inf : tensor<32xf32>
    %ay = arith.cmpf oeq, %y, %inf : tensor<32xf32>
    %empty = arith.andi %ax, %ay : tensor<32xi1>
    %value = arith.select %empty, %inf, %z : tensor<32xi1>, tensor<32xf32>
    scf.yield %value : tensor<32xf32>
  }
  %rev = scf.for %j = %one to %n step %one iter_args(%state = %fwd) -> tensor<32xf32> : i32 {
    %pos = arith.subi %j, %one : i32
    %last = arith.subi %end, %two : i32
    %k = arith.subi %last, %pos : i32
    %read = arith.index_castui %k : i32 to index
    %other = arith.index_castui %pos : i32 to index
    %left = memref.load %a[%read] : memref<?xtensor<32xf32>>
    %right = memref.load %b[%read] : memref<?xtensor<32xf32>>
    %max = arith.maxnumf %left, %right : tensor<32xf32>
    %dl = arith.subf %left, %max : tensor<32xf32>
    %el = math.exp %dl fastmath<fast> : tensor<32xf32>
    %dr = arith.subf %right, %max : tensor<32xf32>
    %er = math.exp %dr : tensor<32xf32>
    %total = arith.addf %el, %er : tensor<32xf32>
    %lx = arith.cmpf oeq, %left, %inf : tensor<32xf32>
    %ly = arith.cmpf oeq, %right, %inf : tensor<32xf32>
    %empty = arith.andi %lx, %ly : tensor<32xi1>
    %out = arith.select %empty, %inf, %total : tensor<32xi1>, tensor<32xf32>
    %next = arith.addf %out, %state : tensor<32xf32>
    scf.yield %next : tensor<32xf32>
  }
  memref.dealloc %a : memref<?xtensor<32xf32>>
  memref.dealloc %b : memref<?xtensor<32xf32>>
  tt.return %rev : tensor<32xf32>
}
