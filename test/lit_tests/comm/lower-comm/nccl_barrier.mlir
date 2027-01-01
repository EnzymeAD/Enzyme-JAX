// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit -split-input-file %s | FileCheck %s

func.func @constant() {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  comm.nccl.barrier %comm : !comm.nccl.comm
  return
}

// The barrier is an in-place allreduce on a scratch buffer.

// CHECK-LABEL: func.func @constant
// CHECK: %[[SCRATCH:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclAllReduce[count=1,datatype=2,redop=0,comm=4660]" (%[[SCRATCH]], {{.*}}) <{{.*}}operand_index = 0,{{.*}}> {enzymexla.require_jit_ordering}

// -----

func.func @dynamic(%comm: !comm.nccl.comm) {
  comm.nccl.barrier %comm : !comm.nccl.comm
  return
}

// CHECK-LABEL: func.func @dynamic
// CHECK: %[[SCRATCH:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclAllReduce[count=1,datatype=2,redop=0]" (%[[SCRATCH]], %arg0) <{{.*}}operand_index = 0,{{.*}}> {enzymexla.require_jit_ordering}
