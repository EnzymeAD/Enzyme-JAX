// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_const mode=ForwardMode" | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | FileCheck %s --check-prefix=REVERSE

func.func @main(%x: tensor<4xf32>, %comm: !comm.mpi.comm) -> tensor<4xf32> {
  comm.mpi.barrier %comm : !comm.mpi.comm
  return %x : tensor<4xf32>
}

// FORWARD-LABEL: func.func @main
// FORWARD-SAME: (%[[X:.+]]: tensor<4xf32>, %[[DX:.+]]: tensor<4xf32>, %[[COMM:.+]]: !comm.mpi.comm) -> (tensor<4xf32>, tensor<4xf32>)
// FORWARD: comm.mpi.barrier %[[COMM]] : !comm.mpi.comm
// FORWARD-NOT: comm.mpi.barrier
// FORWARD: return %[[X]], %[[DX]] : tensor<4xf32>, tensor<4xf32>

// REVERSE-LABEL: func.func @main
// REVERSE-SAME: (%[[X:.+]]: tensor<4xf32>, %[[COMM:.+]]: !comm.mpi.comm, %[[DY:.+]]: tensor<4xf32>) -> tensor<4xf32>
// REVERSE: comm.mpi.barrier %[[COMM]] : !comm.mpi.comm
// REVERSE: comm.mpi.barrier %[[COMM]] : !comm.mpi.comm
// REVERSE: return
