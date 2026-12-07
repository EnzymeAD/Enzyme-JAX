// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Isend=0x1,MPI_Irecv=0x2,MPI_Wait=0x3,MPI_DOUBLE=0x4,MPI_STATUS_IGNORE=0x0" --lower-comm-to-jit --lower-jit="jit=false" --lower-call-ordered %s | FileCheck %s --check-prefix=MPI
// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Isend=0x1,MPI_Irecv=0x2,MPI_Wait=0x3,MPI_DOUBLE=0x4,MPI_STATUS_IGNORE=0x0" --lower-comm-to-jit --fuse-jit="dag=false adjacent=true" --lower-jit="jit=false" --lower-call-ordered %s | FileCheck %s --check-prefix=MPI-LOWERED
// RUN: enzymexlamlir-opt --legalize-mpi-to-nccl --lower-comm-to-jit --lower-jit="jit=false" --lower-call-ordered %s | FileCheck %s --check-prefix=NCCL
// RUN: enzymexlamlir-opt --legalize-mpi-to-nccl --lower-comm-to-jit --fuse-jit="dag=false adjacent=true" --lower-jit="jit=false" --lower-call-ordered %s | FileCheck %s --check-prefix=NCCL-LOWERED

// Each mpi.wait completes its request separately. If XLA reordered the
// resulting calls, they could deadlock against the peer.

func.func @main(%send_buffer: tensor<4xf64>, %peer: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) -> tensor<4xf64> {
  %send_request = comm.mpi.isend %send_buffer, %peer, %tag, %comm : (tensor<4xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> !comm.mpi.request
  %send_synced = comm.mpi.wait %send_request, %send_buffer : tensor<4xf64>
  %recv_buffer, %recv_request = comm.mpi.irecv %peer, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<4xf64>, !comm.mpi.request)
  %recv_synced = comm.mpi.wait %recv_request, %recv_buffer : tensor<4xf64>
  return %recv_synced : tensor<4xf64>
}


// The token chains the four calls in program order. Each wait only takes its
// request; the buffer it completes is tied to the token the wait returns.

// MPI-LABEL: func.func @main
// MPI-SAME:                 (%[[SEND_BUFFER:[^:]+]]: tensor<4xf64>
// MPI: %[[TOKEN:.+]] = stablehlo.after_all : !stablehlo.token
// MPI: %[[SEND:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND_BUFFER]], {{.*}}, %[[TOKEN]]) {{.*}} -> (tensor<i64>, !stablehlo.token)
// MPI: %[[SEND_WAIT:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND]]#0, %[[SEND]]#1) {{.*}} -> (tensor<i64>, !stablehlo.token)
// MPI: %[[SEND_SYNCED:.+]]:2 = stablehlo.optimization_barrier %[[SEND_BUFFER]], %[[SEND_WAIT]]#1 : tensor<4xf64>, !stablehlo.token
// MPI: %[[RECV:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}, %[[SEND_SYNCED]]#1) {{.*}} -> (tensor<4xf64>, tensor<i64>, !stablehlo.token)
// MPI: %[[RECV_WAIT:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%[[RECV]]#1, %[[RECV]]#2) {{.*}} -> (tensor<i64>, !stablehlo.token)
// MPI: %[[RECV_SYNCED:.+]]:2 = stablehlo.optimization_barrier %[[RECV]]#0, %[[RECV_WAIT]]#1 : tensor<4xf64>, !stablehlo.token
// MPI: return %[[RECV_SYNCED]]#0 : tensor<4xf64>


// The waits are not jit_calls fuse-jit sees, so no two ordered calls are
// adjacent and nothing is fused.

// MPI-LOWERED-LABEL: func.func @main
// MPI-LOWERED: %[[TOKEN:.+]] = stablehlo.after_all : !stablehlo.token
// MPI-LOWERED: %[[SEND:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}, %[[TOKEN]])
// MPI-LOWERED: %[[SEND_WAIT:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND]]#0, %[[SEND]]#1)
// MPI-LOWERED: %[[SEND_SYNCED:.+]]:2 = stablehlo.optimization_barrier {{.*}}, %[[SEND_WAIT]]#1
// MPI-LOWERED: %[[RECV:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}, %[[SEND_SYNCED]]#1)
// MPI-LOWERED: %[[RECV_WAIT:.+]]:2 = stablehlo.custom_call @enzymexla_compile_cpu(%[[RECV]]#1, %[[RECV]]#2)
// MPI-LOWERED: %[[RECV_SYNCED:.+]]:2 = stablehlo.optimization_barrier %[[RECV]]#0, %[[RECV_WAIT]]#1
// MPI-LOWERED: return %[[RECV_SYNCED]]#0 : tensor<4xf64>


// Without fusion, the token chains the send and the receive in program order.

// NCCL-LABEL: func.func @main
// NCCL: %[[TOKEN:.+]] = stablehlo.after_all : !stablehlo.token
// NCCL: %[[SEND:.+]] = stablehlo.custom_call @enzymexla_compile_gpu({{.*}}, %[[TOKEN]]) {{.*}} -> !stablehlo.token
// NCCL: %[[RECV:.+]]:2 = stablehlo.custom_call @enzymexla_compile_gpu({{.*}}, %[[SEND]]) {{.*}} -> (tensor<4xf64>, !stablehlo.token)
// NCCL: return %[[RECV]]#0 : tensor<4xf64>


// The fused call takes a token and returns it as its last result.

// NCCL-LOWERED-LABEL: func.func @main
// NCCL-LOWERED: %[[TOKEN:.+]] = stablehlo.after_all : !stablehlo.token
// NCCL-LOWERED: %[[RESULT:.+]]:2 = stablehlo.custom_call @enzymexla_compile_gpu({{.*}}, %[[TOKEN]]) {{.*}}output_tuple_indices = [1], operand_index = 10{{.*}} -> (tensor<4xf64>, !stablehlo.token)
// NCCL-LOWERED: return %[[RESULT]]#0 : tensor<4xf64>
