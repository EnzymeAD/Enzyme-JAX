// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(llvm-to-affine-access)" | FileCheck %s

// 10-level arith.addi diamond DAG: exercises MemrefLoadAffineApply's O(V+E)
// post-order DFS and reverse-postorder signed coefficient propagation.
module {
  func.func @diamond_addi_load(%buf: memref<?xf32>) {
    affine.for %i = 0 to 10 {
      %v0 = arith.addi %i, %i : index
      %v1 = arith.addi %v0, %v0 : index
      %v2 = arith.addi %v1, %v1 : index
      %v3 = arith.addi %v2, %v2 : index
      %v4 = arith.addi %v3, %v3 : index
      %v5 = arith.addi %v4, %v4 : index
      %v6 = arith.addi %v5, %v5 : index
      %v7 = arith.addi %v6, %v6 : index
      %v8 = arith.addi %v7, %v7 : index
      %v9 = arith.addi %v8, %v8 : index
      %val = memref.load %buf[%v9] : memref<?xf32>
      affine.store %val, %buf[%i] : memref<?xf32>
    }
    return
  }
}

// CHECK: #map = affine_map<(d0) -> (d0 * 1024)>
// CHECK-LABEL: func.func @diamond_addi_load
// CHECK: %{{.*}} = affine.apply #map(%arg1)
// CHECK-NEXT: %{{.*}} = memref.load %arg0[%{{.*}}] : memref<?xf32>
