// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shift gradient-args=0,1 gradient-grid=4,1,1 gradient-constants=2,0 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=GATHER
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shift gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shift gradient-args=0,1 gradient-grid=4,1,1 gradient-constants=2,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shift gradient-args=0,1 gradient-grid=4,2,1 gradient-constants=2,0 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shift gradient-args=0,1 gradient-grid=4,1,1 gradient-constants=2,0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// A two-element shift with a strided source. Each dx[i] gathers from
// dy[2*i+4]. The last program has only six valid lanes. A missing first
// contribution, a dynamic mask, multiple owners or a prefilled gradient
// prevent the rewrite.
// GATHER-LABEL: tt.func @shift(
// GATHER-SAME: enzyme.written_elements = 32
// GATHER-DAG: %[[CUTOFF:.*]] = arith.constant dense<6> : tensor<8xi32>
// GATHER-DAG: %[[DELTA:.*]] = arith.constant dense<4> : tensor<8xi32>
// GATHER: tt.load %[[SRC:[0-9]+]] :
// GATHER-NOT: tt.atomic_rmw
// GATHER: tt.get_num_programs x
// GATHER: arith.cmpi slt, %{{.*}}, %[[CUTOFF]]
// GATHER: %[[MASK:.*]] = arith.ori
// GATHER: %[[PTR:.*]] = tt.addptr %[[SRC]], %[[DELTA]]
// GATHER: tt.load %[[PTR]], %[[MASK]],
// GATHER: tt.elementwise_inline_asm
// GATHER-SAME: add.rn.f16
// GATHER: tt.store
// GATHER-NEXT: tt.return
// KEEP-LABEL: tt.func @shift(
// KEEP-NOT: tt.get_num_programs
// KEEP-COUNT-2: tt.atomic_rmw
// KEEP-NEXT: tt.return
tt.func @shift(%dx: !tt.ptr<f16>, %dy: !tt.ptr<f16>, %lo: i32) {
  %width = arith.constant 8 : i32
  %two = arith.constant dense<2> : tensor<8xi32>
  %zero = arith.constant dense<0.0> : tensor<8xf16>
  %pid = tt.get_program_id x : i32
  %start = arith.muli %pid, %width : i32
  %base = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %base, %lane : tensor<8xi32>
  %prev = arith.subi %i, %two : tensor<8xi32>
  %low = tt.splat %lo : i32 -> tensor<8xi32>
  %ok = arith.cmpi sge, %prev, %low : tensor<8xi32>
  %x = tt.splat %dx : !tt.ptr<f16> -> tensor<8x!tt.ptr<f16>>
  %y = tt.splat %dy : !tt.ptr<f16> -> tensor<8x!tt.ptr<f16>>
  %j = arith.muli %i, %two : tensor<8xi32>
  %src = tt.addptr %y, %j : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %here = tt.addptr %x, %i : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %there = tt.addptr %x, %prev : tensor<8x!tt.ptr<f16>>, tensor<8xi32>
  %value = tt.load %src : tensor<8x!tt.ptr<f16>>
  %negative = arith.subf %zero, %value : tensor<8xf16>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %there, %value, %ok : (tensor<8x!tt.ptr<f16>>, tensor<8xf16>, tensor<8xi1>) -> tensor<8xf16>
  %b = tt.atomic_rmw fadd, relaxed, gpu, %here, %negative : (tensor<8x!tt.ptr<f16>>, tensor<8xf16>) -> tensor<8xf16>
  tt.return
}

// The seed is consumed here. Another program could clear the neighboring
// row before this program reloads it.
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=consume gradient-args=0,1 gradient-grid=4,1,1 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=CONSUME
// CONSUME-LABEL: tt.func @consume(
// CONSUME: tt.store
// CONSUME-COUNT-2: tt.atomic_rmw
tt.func @consume(%dx: !tt.ptr<bf16>, %dy: !tt.ptr<bf16>) {
  %width = arith.constant 8 : i32
  %one = arith.constant dense<1> : tensor<8xi32>
  %zero = arith.constant dense<0> : tensor<8xi32>
  %clear = arith.constant dense<0.0> : tensor<8xbf16>
  %pid = tt.get_program_id x : i32
  %start = arith.muli %pid, %width : i32
  %base = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %i = arith.addi %base, %lane : tensor<8xi32>
  %prev = arith.subi %i, %one : tensor<8xi32>
  %ok = arith.cmpi sge, %prev, %zero : tensor<8xi32>
  %x = tt.splat %dx : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %y = tt.splat %dy : !tt.ptr<bf16> -> tensor<8x!tt.ptr<bf16>>
  %src = tt.addptr %y, %i : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
  %here = tt.addptr %x, %i : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
  %there = tt.addptr %x, %prev : tensor<8x!tt.ptr<bf16>>, tensor<8xi32>
  %value = tt.load %src : tensor<8x!tt.ptr<bf16>>
  tt.store %src, %clear : tensor<8x!tt.ptr<bf16>>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %here, %value : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>) -> tensor<8xbf16>
  %b = tt.atomic_rmw fadd, relaxed, gpu, %there, %value, %ok : (tensor<8x!tt.ptr<bf16>>, tensor<8xbf16>, tensor<8xi1>) -> tensor<8xbf16>
  tt.return
}
