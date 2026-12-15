// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Isend=0x1,MPI_Irecv=0x2,MPI_Wait=0x3,MPI_DOUBLE=0x4,MPI_Waitall=0x5,MPI_COMM_WORLD=0x6,MPI_STATUS_IGNORE=0x0,MPI_STATUSES_IGNORE=0x0" --lower-comm-to-jit --canonicalize --mark-func-memory-effects --canonicalize --lower-jit="jit=false" --drop-unsupported-attributes %s | FileCheck %s

func.func @one_side_halo_exchange_wait(%send_buffer: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>) {
  %comm = comm.mpi.constant #comm.mpi.comm<MPI_COMM_WORLD> : !comm.mpi.comm
  %peer = stablehlo.constant dense<1> : tensor<i32>
  %tag = stablehlo.constant dense<10> : tensor<i32>
  %received, %recv_request = comm.mpi.irecv %peer, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %send_buffer_alias, %send_request = comm.mpi.isend %send_buffer, %peer, %tag, %comm : (tensor<5xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %recv_synced = comm.mpi.wait %recv_request, %received : tensor<5xf64>
  %send_synced = comm.mpi.wait %send_request, %send_buffer_alias : tensor<5xf64>
  return %send_synced, %recv_synced : tensor<5xf64>, tensor<5xf64>
}

// CHECK-LABEL: func.func @one_side_halo_exchange_wait
// CHECK-SAME:                                        (%[[SEND_BUFFER:[^:]+]]: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>)
// CHECK: %[[RECV:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[SEND:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND_BUFFER]], {{.*}}, %[[RECV]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[RECV_WAIT:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[RECV]]#1, %[[RECV]]#0, %[[SEND]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 2, operand_tuple_indices = []>]{{.*}} -> (tensor<i64>, tensor<5xf64>, !stablehlo.token)
// CHECK: %[[SEND_WAIT:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND]]#1, %[[SEND]]#0, %[[RECV_WAIT]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 2, operand_tuple_indices = []>]{{.*}} -> (tensor<i64>, tensor<5xf64>, !stablehlo.token)
// CHECK: return %[[SEND_WAIT]]#1, %[[RECV_WAIT]]#1 : tensor<5xf64>, tensor<5xf64>

func.func @one_side_halo_exchange_waitall(%send_buffer: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>) {
  %comm = comm.mpi.constant #comm.mpi.comm<MPI_COMM_WORLD> : !comm.mpi.comm
  %peer = stablehlo.constant dense<1> : tensor<i32>
  %tag = stablehlo.constant dense<10> : tensor<i32>
  %received, %recv_request = comm.mpi.irecv %peer, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %send_buffer_alias, %send_request = comm.mpi.isend %send_buffer, %peer, %tag, %comm : (tensor<5xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %synced:2 = comm.mpi.waitall requests = (%recv_request, %send_request), buffers = (%received, %send_buffer_alias) : tensor<5xf64>, tensor<5xf64>
  return %synced#1, %synced#0 : tensor<5xf64>, tensor<5xf64>
}

// CHECK-LABEL: func.func @one_side_halo_exchange_waitall
// CHECK-SAME:                                           (%[[SEND_BUFFER:[^:]+]]: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>)
// CHECK: %[[RECV:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[SEND:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND_BUFFER]], {{.*}}, %[[RECV]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[WAIT:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[RECV]]#1, %[[SEND]]#1, %[[RECV]]#0, %[[SEND]]#0, %[[SEND]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 2, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 3, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 4, operand_tuple_indices = []>]{{.*}} -> (tensor<5xf64>, tensor<5xf64>, !stablehlo.token)
// CHECK: return %[[WAIT]]#1, %[[WAIT]]#0 : tensor<5xf64>, tensor<5xf64>
