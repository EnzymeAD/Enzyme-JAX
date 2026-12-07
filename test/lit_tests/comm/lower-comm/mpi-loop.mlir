// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_DOUBLE=0x3,MPI_Irecv=0x1,MPI_STATUS_IGNORE=0x0" --lower-comm-to-jit --reconcile-unrealized-casts --canonicalize %s | FileCheck %s

func.func @while_loop_wait(%src: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) -> tensor<4xf64> {
  %buffer0, %request0 = comm.mpi.irecv %src, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<4xf64>, !comm.mpi.request)
  %request_cast = builtin.unrealized_conversion_cast %request0 : !comm.mpi.request to tensor<i64>
  %loop:2 = stablehlo.while(%buffer = %buffer0, %request = %request_cast) : tensor<4xf64>, tensor<i64>
  cond {
    %always_true = stablehlo.constant dense<1> : tensor<i1>
    stablehlo.return %always_true : tensor<i1>
  } do {
    %request_from_cast = builtin.unrealized_conversion_cast %request : tensor<i64> to !comm.mpi.request
    %synced = comm.mpi.wait %request_from_cast, %buffer : tensor<4xf64>
    %next_buffer, %next_request0 = comm.mpi.irecv %src, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<4xf64>, !comm.mpi.request)
    %next_request = builtin.unrealized_conversion_cast %next_request0 : !comm.mpi.request to tensor<i64>
    stablehlo.return %next_buffer, %next_request : tensor<4xf64>, tensor<i64>
  }
  %last_request = builtin.unrealized_conversion_cast %loop#1 : tensor<i64> to !comm.mpi.request
  %last_synced = comm.mpi.wait %last_request, %loop#0 : tensor<4xf64>
  return %last_synced : tensor<4xf64>
}

// CHECK-LABEL: func.func @while_loop_wait
// CHECK-SAME:                       (%arg0: tensor<i32>, %arg1: tensor<i32>, %arg2: tensor<i64>) -> tensor<4xf64> {
// CHECK:        %[[TRUE:.*]] = stablehlo.constant dense<true> : tensor<i1>
// CHECK:        %[[RECV0:[^:]+]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Irecv
// CHECK-NEXT:   %[[LOOP:[^:]+]]:2 = stablehlo.while(%[[BUFFER:[^ ]+]] = %[[RECV0]]#0, %[[REQUEST:[^ ]+]] = %[[RECV0]]#1) : tensor<4xf64>, tensor<i64>
// CHECK-NEXT:   cond {
// CHECK-NEXT:     stablehlo.return %[[TRUE]] : tensor<i1>
// CHECK-NEXT:   } do {
// CHECK-NEXT:     enzymexla.call_ordered -> tensor<4xf64> {
// CHECK-NEXT:     ^bb0(%[[TOKEN:.*]]: !stablehlo.token):
// CHECK-NEXT:       %[[WAIT:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Wait (%[[REQUEST]], %[[TOKEN]])
// CHECK-NEXT:       %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[BUFFER]], %[[WAIT]]#1
// CHECK-NEXT:       enzymexla.call_ordered_yield %[[BARRIER]]#1, %[[BARRIER]]#0
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[RECV:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Irecv
// CHECK-NEXT:     stablehlo.return %[[RECV]]#0, %[[RECV]]#1 : tensor<4xf64>, tensor<i64>
// CHECK-NEXT:   }
// CHECK-NEXT:   %[[LAST_SYNCED:[^ ]+]] = enzymexla.call_ordered -> tensor<4xf64> {
// CHECK-NEXT:   ^bb0(%[[TOKEN:.*]]: !stablehlo.token):
// CHECK-NEXT:     %[[WAIT:.*]]:2 = enzymexla.jit_call @enzymexla_jitwrap_MPI_Wait (%[[LOOP]]#1, %[[TOKEN]])
// CHECK-NEXT:     %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier %[[LOOP]]#0, %[[WAIT]]#1
// CHECK-NEXT:     enzymexla.call_ordered_yield %[[BARRIER]]#1, %[[BARRIER]]#0
// CHECK-NEXT:   }
// CHECK-NEXT:   return %[[LAST_SYNCED]] : tensor<4xf64>
// CHECK-NEXT: }
