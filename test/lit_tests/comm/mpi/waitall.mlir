// RUN: enzymexlamlir-opt %s -split-input-file -verify-diagnostics | FileCheck %s


// CHECK: func.func @single(%[[REQ:.*]]: !comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32> {
func.func @single(%req : !comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32> {
    // CHECK-NEXT: %[[v0:.*]] = comm.mpi.waitall %[[REQ]] : (!comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32>
    %0 = comm.mpi.waitall %req : (!comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
}

// -----

// CHECK: func.func @multiple(%[[REQ1:.*]]: !comm.mpi.requested<tensor<4xf32>>, %[[REQ2:.*]]: !comm.mpi.requested<tensor<8xi32>>) -> (tensor<4xf32>, tensor<8xi32>) {
func.func @multiple(%req1 : !comm.mpi.requested<tensor<4xf32>>, %req2 : !comm.mpi.requested<tensor<8xi32>>) -> (tensor<4xf32>, tensor<8xi32>) {
    // CHECK-NEXT: %[[v0:.*]]:2 = comm.mpi.waitall %[[REQ1]], %[[REQ2]] : (!comm.mpi.requested<tensor<4xf32>>, !comm.mpi.requested<tensor<8xi32>>) -> (tensor<4xf32>, tensor<8xi32>)
    %0:2 = comm.mpi.waitall %req1, %req2 : (!comm.mpi.requested<tensor<4xf32>>, !comm.mpi.requested<tensor<8xi32>>) -> (tensor<4xf32>, tensor<8xi32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<8xi32>
}

// -----

func.func @extra_result(%req : !comm.mpi.requested<tensor<4xf32>>) -> (tensor<4xf32>, tensor<4xf32>) {
    // expected-error @+1 {{expected one result per request, but got 2 results for 1 requests}}
    %0:2 = comm.mpi.waitall %req : (!comm.mpi.requested<tensor<4xf32>>) -> (tensor<4xf32>, tensor<4xf32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
}

// -----

func.func @mismatched_buffer(%req : !comm.mpi.requested<tensor<4xf32>>) -> tensor<8xf32> {
    // expected-error @+1 {{expected result #0 to be}}
    %0 = comm.mpi.waitall %req : (!comm.mpi.requested<tensor<4xf32>>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
}
