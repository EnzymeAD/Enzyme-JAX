// RUN: enzymexlamlir-opt %s | FileCheck %s


// CHECK: func.func @main(%[[REQUEST:.*]]: !comm.mpi.request, %[[BUF:.*]]: tensor<4xf32>) -> tensor<4xf32> {
func.func @main(%request : !comm.mpi.request, %buf : tensor<4xf32>) -> tensor<4xf32> {
    // CHECK-NEXT: %[[v0:.*]] = comm.mpi.wait %[[REQUEST]], %[[BUF]] : tensor<4xf32>
    %0 = comm.mpi.wait %request, %buf : tensor<4xf32>
    return %0 : tensor<4xf32>
}

// CHECK: func.func @legacy(%[[REQUEST:.*]]: !comm.mpi.request) {
func.func @legacy(%request : !comm.mpi.request) {
    // CHECK-NEXT: comm.mpi.wait %[[REQUEST]] : !comm.mpi.request
    comm.mpi.wait %request : !comm.mpi.request
    return
}
