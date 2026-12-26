// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(gpu-polyhedral-opt{block-size-x=16 block-size-y=16 tile-size=16},lower-affine,convert-parallel-to-gpu1,gpu-kernel-outlining,convert-parallel-to-gpu2{backend=cuda})" | FileCheck %s

module {
  func.func @matmul_e2e(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          affine.for %k = 0 to 64 {
            %a = affine.load %A[%i, %k] : memref<64x64xf32>
            %b = affine.load %B[%k, %j] : memref<64x64xf32>
            %c = affine.load %C[%i, %j] : memref<64x64xf32>
            %prod = arith.mulf %a, %b : f32
            %sum = arith.addf %c, %prod : f32
            affine.store %sum, %C[%i, %j] : memref<64x64xf32>
          }
        }
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    return
  }
}

// CHECK-LABEL: func.func @matmul_e2e(
// CHECK-SAME:      %[[A:[^:]+]]: memref<64x64xf32>, %[[B:[^:]+]]: memref<64x64xf32>, %[[C:[^:]+]]: memref<64x64xf32>)
// CHECK-DAG:     %[[TRUE:.+]] = arith.constant true
// CHECK-DAG:     %[[C16:.+]] = arith.constant 16 : index
// CHECK-DAG:     %[[C4:.+]] = arith.constant 4 : index
// CHECK-DAG:     %[[C1:.+]] = arith.constant 1 : index
// CHECK:         "enzymexla.gpu_error"() ({
// CHECK-NEXT:      scf.if %[[TRUE]] {
// CHECK-NEXT:        gpu.launch_func @[[MOD:.+]]::@[[KERNEL:[^ ]+]] blocks in (%[[C4]], %[[C4]], %[[C1]]) threads in (%[[C16]], %[[C16]], %[[C1]]) args(%[[A]] : memref<64x64xf32>, %[[B]] : memref<64x64xf32>, %[[C]] : memref<64x64xf32>)
// CHECK-NEXT:      }
// CHECK-NEXT:      "enzymexla.polygeist_yield"() : () -> ()
// CHECK-NEXT:    })
// CHECK-NEXT:    return

// CHECK:       gpu.module @[[MOD]]
// CHECK:         gpu.func @[[KERNEL]](%[[KA:[^:]+]]: memref<64x64xf32>, %[[KB:[^:]+]]: memref<64x64xf32>, %[[KC:[^:]+]]: memref<64x64xf32>) kernel attributes {known_block_size = array<i32: 16, 16, 1>, known_grid_size = array<i32: 4, 4, 1>}
// CHECK-DAG:       %[[K4:.+]] = arith.constant 4 : index
// CHECK-DAG:       %[[K1:.+]] = arith.constant 1 : index
// CHECK-DAG:       %[[K0:.+]] = arith.constant 0 : index
// CHECK-DAG:       %[[K16:.+]] = arith.constant 16 : index
// CHECK-DAG:       %[[BX:.+]] = gpu.block_id x
// CHECK-DAG:       %[[BY:.+]] = gpu.block_id y
// CHECK-DAG:       %[[TX:.+]] = gpu.thread_id x
// CHECK-DAG:       %[[TY:.+]] = gpu.thread_id y
// CHECK:           scf.for %[[KT:.+]] = %[[K0]] to %[[K4]] step %[[K1]] {
// CHECK-NEXT:        scf.for %[[KK:.+]] = %[[K0]] to %[[K16]] step %[[K1]] {
// A[by * 16 + ty, kt * 16 + kk]
// CHECK-NEXT:          %[[ROW0:.+]] = arith.muli %[[BY]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[I0:.+]] = arith.addi %[[ROW0]], %[[TY]] : index
// CHECK-NEXT:          %[[KOFF0:.+]] = arith.muli %[[KT]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[K_A:.+]] = arith.addi %[[KOFF0]], %[[KK]] : index
// CHECK-NEXT:          %[[VA:.+]] = memref.load %[[KA]][%[[I0]], %[[K_A]]] : memref<64x64xf32>
// B[kt * 16 + kk, bx * 16 + tx]
// CHECK-NEXT:          %[[KOFF1:.+]] = arith.muli %[[KT]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[K_B:.+]] = arith.addi %[[KOFF1]], %[[KK]] : index
// CHECK-NEXT:          %[[COL0:.+]] = arith.muli %[[BX]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[J0:.+]] = arith.addi %[[COL0]], %[[TX]] : index
// CHECK-NEXT:          %[[VB:.+]] = memref.load %[[KB]][%[[K_B]], %[[J0]]] : memref<64x64xf32>
// C[by * 16 + ty, bx * 16 + tx]
// CHECK-NEXT:          %[[ROW1:.+]] = arith.muli %[[BY]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[I1:.+]] = arith.addi %[[ROW1]], %[[TY]] : index
// CHECK-NEXT:          %[[COL1:.+]] = arith.muli %[[BX]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[J1:.+]] = arith.addi %[[COL1]], %[[TX]] : index
// CHECK-NEXT:          %[[VC:.+]] = memref.load %[[KC]][%[[I1]], %[[J1]]] : memref<64x64xf32>
// CHECK-NEXT:          %[[PROD:.+]] = arith.mulf %[[VA]], %[[VB]] : f32
// CHECK-NEXT:          %[[SUM:.+]] = arith.addf %[[VC]], %[[PROD]] : f32
// CHECK-NEXT:          %[[ROW2:.+]] = arith.muli %[[BY]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[I2:.+]] = arith.addi %[[ROW2]], %[[TY]] : index
// CHECK-NEXT:          %[[COL2:.+]] = arith.muli %[[BX]], %[[K16]] overflow<nsw> : index
// CHECK-NEXT:          %[[J2:.+]] = arith.addi %[[COL2]], %[[TX]] : index
// CHECK-NEXT:          memref.store %[[SUM]], %[[KC]][%[[I2]], %[[J2]]] : memref<64x64xf32>
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      gpu.return
