// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_const,enzyme_const,enzyme_const mode=ForwardMode" | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const,enzyme_const,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | FileCheck %s --check-prefix=REVERSE

func.func @main(%x: tensor<4xf32>, %dest: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) -> tensor<4xf32> {
  comm.mpi.send %x, %dest, %tag, %comm : tensor<4xf32>, tensor<i32>, tensor<i32>, !comm.mpi.comm
  return %x : tensor<4xf32>
}

// FORWARD-LABEL: func.func @main
// FORWARD-SAME: (%[[X:.+]]: tensor<4xf32>, %[[DX:.+]]: tensor<4xf32>, %[[DEST:.+]]: tensor<i32>, %[[TAG:.+]]: tensor<i32>, %[[COMM:.+]]: !comm.mpi.comm) -> (tensor<4xf32>, tensor<4xf32>)
// FORWARD: comm.mpi.send %[[DX]], %[[DEST]], %[[TAG]], %[[COMM]] : {{.*}}
// FORWARD: comm.mpi.send %[[X]], %[[DEST]], %[[TAG]], %[[COMM]] : {{.*}}
// FORWARD: return %[[X]], %[[DX]] : tensor<4xf32>, tensor<4xf32>

// REVERSE-LABEL: func.func @main
// REVERSE-SAME: (%[[X:.+]]: tensor<4xf32>, %[[DEST:.+]]: tensor<i32>, %[[TAG:.+]]: tensor<i32>, %[[COMM:.+]]: !comm.mpi.comm, %[[DY:.+]]: tensor<4xf32>) -> tensor<4xf32>
// REVERSE: comm.mpi.send %[[X]], %[[DEST]], %[[TAG]], %[[COMM]] : {{.*}}
// REVERSE: %[[RECV:.+]] = comm.mpi.recv %[[DEST]], %[[TAG]], %[[COMM]] : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> tensor<4xf32>
// REVERSE: %[[DX:.+]] = stablehlo.add %[[DY]], %[[RECV]] : tensor<4xf32>
// REVERSE: return %[[DX]] : tensor<4xf32>
