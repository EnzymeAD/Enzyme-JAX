// RUN: enzymexlamlir-opt --map-symbol="symbols=MPI_Isend=0x1,MPI_Irecv=0x2,MPI_Wait=0x3,MPI_DOUBLE=0x4,MPI_Waitall=0x5,MPI_COMM_WORLD=0x6,MPI_STATUS_IGNORE=0x0,MPI_STATUSES_IGNORE=0x0" --lower-comm-to-jit --canonicalize --mark-func-memory-effects --canonicalize --lower-jit="jit=false" --drop-unsupported-attributes %s | FileCheck %s

// Two-sided halo exchange with the same peer

func.func @two_side_halo_exchange_wait(%send_west: tensor<5xf64>, %send_east: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>) {
  %comm = comm.mpi.constant #comm.mpi.comm<MPI_COMM_WORLD> : !comm.mpi.comm
  %peer = stablehlo.constant dense<1> : tensor<i32>
  %tag = stablehlo.constant dense<10> : tensor<i32>
  %tag_next = stablehlo.constant dense<11> : tensor<i32>
  %recv_west_buffer, %recv_west_request = comm.mpi.irecv %peer, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %recv_east_buffer, %recv_east_request = comm.mpi.irecv %peer, %tag_next, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %send_west_alias, %send_west_request = comm.mpi.isend %send_west, %peer, %tag_next, %comm : (tensor<5xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %send_east_alias, %send_east_request = comm.mpi.isend %send_east, %peer, %tag, %comm : (tensor<5xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %recv_west_synced = comm.mpi.wait %recv_west_request, %recv_west_buffer : tensor<5xf64>
  %recv_east_synced = comm.mpi.wait %recv_east_request, %recv_east_buffer : tensor<5xf64>
  %send_west_synced = comm.mpi.wait %send_west_request, %send_west_alias : tensor<5xf64>
  %send_east_synced = comm.mpi.wait %send_east_request, %send_east_alias : tensor<5xf64>
  return %send_west_synced, %send_east_synced, %recv_west_synced, %recv_east_synced : tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>
}

// CHECK-LABEL: func.func @two_side_halo_exchange_wait
// CHECK-SAME:                                        (%[[SEND_WEST:[^:]+]]: tensor<5xf64>, %[[SEND_EAST:[^:]+]]: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>)
// CHECK: %[[RECV_WEST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[RECV_EAST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}, %[[RECV_WEST]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[ISEND_WEST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND_WEST]], {{.*}}, %[[RECV_EAST]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[ISEND_EAST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND_EAST]], {{.*}}, %[[ISEND_WEST]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[RECV_WEST_WAIT:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[RECV_WEST]]#1, %[[RECV_WEST]]#0, %[[ISEND_EAST]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 2, operand_tuple_indices = []>]{{.*}} -> (tensor<i64>, tensor<5xf64>, !stablehlo.token)
// CHECK: %[[RECV_EAST_WAIT:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[RECV_EAST]]#1, %[[RECV_EAST]]#0, %[[RECV_WEST_WAIT]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 2, operand_tuple_indices = []>]{{.*}} -> (tensor<i64>, tensor<5xf64>, !stablehlo.token)
// CHECK: %[[SEND_WEST_WAIT:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[ISEND_WEST]]#1, %[[ISEND_WEST]]#0, %[[RECV_EAST_WAIT]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 2, operand_tuple_indices = []>]{{.*}} -> (tensor<i64>, tensor<5xf64>, !stablehlo.token)
// CHECK: %[[SEND_EAST_WAIT:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[ISEND_EAST]]#1, %[[ISEND_EAST]]#0, %[[SEND_WEST_WAIT]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 2, operand_tuple_indices = []>]{{.*}} -> (tensor<i64>, tensor<5xf64>, !stablehlo.token)
// CHECK: return %[[SEND_WEST_WAIT]]#1, %[[SEND_EAST_WAIT]]#1, %[[RECV_WEST_WAIT]]#1, %[[RECV_EAST_WAIT]]#1 : tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>

func.func @two_side_halo_exchange_waitall(%send_west: tensor<5xf64>, %send_east: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>) {
  %comm = comm.mpi.constant #comm.mpi.comm<MPI_COMM_WORLD> : !comm.mpi.comm
  %peer = stablehlo.constant dense<1> : tensor<i32>
  %tag = stablehlo.constant dense<10> : tensor<i32>
  %tag_next = stablehlo.constant dense<11> : tensor<i32>
  %recv_west_buffer, %recv_west_request = comm.mpi.irecv %peer, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %recv_east_buffer, %recv_east_request = comm.mpi.irecv %peer, %tag_next, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %send_west_alias, %send_west_request = comm.mpi.isend %send_west, %peer, %tag_next, %comm : (tensor<5xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %send_east_alias, %send_east_request = comm.mpi.isend %send_east, %peer, %tag, %comm : (tensor<5xf64>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> (tensor<5xf64>, !comm.mpi.request)
  %synced:4 = comm.mpi.waitall requests = (%recv_west_request, %recv_east_request, %send_west_request, %send_east_request), buffers = (%recv_west_buffer, %recv_east_buffer, %send_west_alias, %send_east_alias) : tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>
  return %synced#2, %synced#3, %synced#0, %synced#1 : tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>
}

// CHECK-LABEL: func.func @two_side_halo_exchange_waitall
// CHECK-SAME:                                           (%[[SEND_WEST:[^:]+]]: tensor<5xf64>, %[[SEND_EAST:[^:]+]]: tensor<5xf64>) -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>)
// CHECK: %[[RECV_WEST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[RECV_EAST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu({{.*}}, %[[RECV_WEST]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[ISEND_WEST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND_WEST]], {{.*}}, %[[RECV_EAST]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[ISEND_EAST:.+]]:3 = stablehlo.custom_call @enzymexla_compile_cpu(%[[SEND_EAST]], {{.*}}, %[[ISEND_WEST]]#2) {{.*}} -> (tensor<5xf64>, tensor<i64>, !stablehlo.token)
// CHECK: %[[WAIT:.+]]:5 = stablehlo.custom_call @enzymexla_compile_cpu(%[[RECV_WEST]]#1, %[[RECV_EAST]]#1, %[[ISEND_WEST]]#1, %[[ISEND_EAST]]#1, %[[RECV_WEST]]#0, %[[RECV_EAST]]#0, %[[ISEND_WEST]]#0, %[[ISEND_EAST]]#0, %[[ISEND_EAST]]#2) {{.*}}output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 4, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 6, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [3], operand_index = 7, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [4], operand_index = 8, operand_tuple_indices = []>]{{.*}} -> (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, !stablehlo.token)
// CHECK: return %[[WAIT]]#2, %[[WAIT]]#3, %[[WAIT]]#0, %[[WAIT]]#1 : tensor<5xf64>, tensor<5xf64>, tensor<5xf64>, tensor<5xf64>
