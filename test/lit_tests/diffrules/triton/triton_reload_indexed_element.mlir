// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=wide gradient-args=2 gradient-grid=8,1,1 noalias-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=WIDE
// RUN: sed 's/arith.extsi/arith.extui/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=wide gradient-args=2 gradient-grid=8,1,1 noalias-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=WIDE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=lookup gradient-args=2 gradient-grid=8,1,1 noalias-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=RELOAD
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=lookup gradient-args=2 gradient-grid=8,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=2 gradient-grid=8,1,1 noalias-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=MASK

// An index outside [0, 8) selects zero. Even the speculative read must
// stay inside the unmasked tile. Add +0 as the other lanes would.
// RELOAD-LABEL: tt.func @lookup(
// RELOAD-DAG: %[[END:.*]] = arith.constant 8 : i32
// RELOAD-DAG: %[[FIRST:.*]] = arith.constant 0 : i32
// RELOAD-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// RELOAD: %[[HIT:.*]] = arith.cmpi ult, %arg1, %[[END]]
// RELOAD: %[[IDX:.*]] = arith.select %[[HIT]], %arg1, %[[FIRST]]
// RELOAD: %[[ADDR:.*]] = tt.addptr %arg0, %[[IDX]] : !tt.ptr<bf16>, i32
// RELOAD: %[[X:.*]] = tt.load %[[ADDR]] : !tt.ptr<bf16>
// RELOAD: %[[F:.*]] = arith.extf %[[X]] : bf16 to f32
// RELOAD: %[[ADD:.*]] = arith.addf %[[F]], %[[ZERO]]
// RELOAD: %[[OUT:.*]] = arith.select %[[HIT]], %[[ADD]], %[[ZERO]]
// RELOAD-NOT: "tt.reduce"
// RELOAD: tt.return %[[OUT]]
// KEEP-LABEL: tt.func @lookup(
// KEEP: "tt.reduce"
tt.func @lookup(%p: !tt.ptr<bf16>, %idx: i32, %grad: !tt.ptr<bf16>) -> f32 {
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %p : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %ptr = tt.addptr %s, %r : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
  %x = tt.load %ptr : tensor<8x!tt.ptr<bf16>>
  %v = arith.extf %x : tensor<8xbf16> to tensor<8xf32>
  %i = tt.splat %idx : i32 -> tensor<8xi32>
  %hit = arith.cmpi eq, %r, %i : tensor<8xi32>
  %zeros = arith.constant dense<0.0> : tensor<8xf32>
  %selected = arith.select %hit, %v, %zeros : tensor<8xi1>, tensor<8xf32>
  %sum = "tt.reduce"(%selected) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %add = arith.addf %a, %b : f32
    tt.reduce.return %add : f32
  }) : (tensor<8xf32>) -> f32
  tt.return %sum : f32
}

// A masked tile need not have valid addresses for all eight lanes.
// MASK-LABEL: tt.func @masked(
// MASK: "tt.reduce"
tt.func @masked(%p: !tt.ptr<f32>, %idx: i32, %grad: !tt.ptr<f32>, %valid: tensor<8xi1>) -> f32 {
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %ptr = tt.addptr %s, %r : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %zeros = arith.constant dense<0.0> : tensor<8xf32>
  %v = tt.load %ptr, %valid, %zeros : tensor<8x!tt.ptr<f32>>
  %i = tt.splat %idx : i32 -> tensor<8xi32>
  %hit = arith.cmpi eq, %r, %i : tensor<8xi32>
  %selected = arith.select %hit, %v, %zeros : tensor<8xi1>, tensor<8xf32>
  %sum = "tt.reduce"(%selected) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %add = arith.addf %a, %b : f32
    tt.reduce.return %add : f32
  }) : (tensor<8xf32>) -> f32
  tt.return %sum : f32
}

// WIDE-LABEL: tt.func @wide(
// WIDE-DAG: %[[END:.*]] = arith.constant 8 : i64
// WIDE-DAG: %[[FIRST:.*]] = arith.constant 0 : i64
// WIDE: %[[HIT:.*]] = arith.cmpi ult, %arg1, %[[END]] : i64
// WIDE: %[[IDX:.*]] = arith.select %[[HIT]], %arg1, %[[FIRST]]
// WIDE: %[[ADDR:.*]] = tt.addptr %arg0, %[[IDX]] : !tt.ptr<bf16>, i64
// WIDE: tt.load %[[ADDR]] : !tt.ptr<bf16>
// WIDE: arith.select %[[HIT]]
// WIDE-NOT: "tt.reduce"
// WIDE: tt.return
tt.func @wide(%p: !tt.ptr<bf16>, %idx: i64, %grad: !tt.ptr<bf16>) -> f32 {
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %p : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %ptr = tt.addptr %s, %r : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
  %x = tt.load %ptr : tensor<8x!tt.ptr<bf16>>
  %v = arith.extf %x : tensor<8xbf16> to tensor<8xf32>
  %lanes = arith.extsi %r : tensor<8xi32> to tensor<8xi64>
  %i = tt.splat %idx : i64 -> tensor<8xi64>
  %hit = arith.cmpi eq, %i, %lanes : tensor<8xi64>
  %zeros = arith.constant dense<0.0> : tensor<8xf32>
  %selected = arith.select %hit, %v, %zeros : tensor<8xi1>, tensor<8xf32>
  %sum = "tt.reduce"(%selected) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %add = arith.addf %a, %b : f32
    tt.reduce.return %add : f32
  }) : (tensor<8xf32>) -> f32
  tt.return %sum : f32
}
