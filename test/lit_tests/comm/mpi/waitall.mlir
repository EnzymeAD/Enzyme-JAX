// RUN: enzymexlamlir-opt %s -split-input-file -verify-diagnostics | FileCheck %s


// CHECK: func.func @single(%[[REQ:.*]]: !comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32> {
func.func @single(%req : !comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32> {
    // CHECK-NEXT: %[[v0:.*]] = comm.mpi.waitall %[[REQ]] : !comm.mpi.requested<tensor<4xf32>>
    %0 = comm.mpi.waitall %req : !comm.mpi.requested<tensor<4xf32>>
    return %0 : tensor<4xf32>
}

// -----

// CHECK: func.func @multiple(%[[REQ1:.*]]: !comm.mpi.requested<tensor<4xf32>>, %[[REQ2:.*]]: !comm.mpi.requested<tensor<8xi32>>) -> (tensor<4xf32>, tensor<8xi32>) {
func.func @multiple(%req1 : !comm.mpi.requested<tensor<4xf32>>, %req2 : !comm.mpi.requested<tensor<8xi32>>) -> (tensor<4xf32>, tensor<8xi32>) {
    // CHECK-NEXT: %[[v0:.*]]:2 = comm.mpi.waitall %[[REQ1]], %[[REQ2]] : !comm.mpi.requested<tensor<4xf32>>, !comm.mpi.requested<tensor<8xi32>>
    %0:2 = comm.mpi.waitall %req1, %req2 : !comm.mpi.requested<tensor<4xf32>>, !comm.mpi.requested<tensor<8xi32>>
    return %0#0, %0#1 : tensor<4xf32>, tensor<8xi32>
}

// -----

func.func @no_requests() {
    // expected-error @+1 {{expected at least one request}}
    "comm.mpi.waitall"() : () -> ()
    return
}

// -----

func.func @extra_result(%req : !comm.mpi.requested<tensor<4xf32>>) -> (tensor<4xf32>, tensor<4xf32>) {
    // expected-error @+2 {{are incompatible with return type(s) of operation}}
    // expected-error @+1 {{failed to infer returned types}}
    %0:2 = "comm.mpi.waitall"(%req) : (!comm.mpi.requested<tensor<4xf32>>) -> (tensor<4xf32>, tensor<4xf32>)
    return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
}

// -----

func.func @mismatched_buffer(%req : !comm.mpi.requested<tensor<4xf32>>) -> tensor<8xf32> {
    // expected-note @+1 {{prior use here}}
    %0 = comm.mpi.waitall %req : !comm.mpi.requested<tensor<4xf32>>
    // expected-error @+1 {{expects different type than prior uses}}
    return %0 : tensor<8xf32>
}

// -----

func.func @mismatched_buffer_generic_syntax(%req : !comm.mpi.requested<tensor<4xf32>>) -> tensor<8xf32> {
    // expected-error @+2 {{op inferred type(s) 'tensor<4xf32>' are incompatible with return type(s) of operation 'tensor<8xf32>'}}
    // expected-error @+1 {{failed to infer returned types}}
    %0 = "comm.mpi.waitall"(%req) : (!comm.mpi.requested<tensor<4xf32>>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
}
