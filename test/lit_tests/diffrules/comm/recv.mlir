// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_dup argTys=enzyme_const,enzyme_const,enzyme_const mode=ForwardMode" | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_const,enzyme_const,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | FileCheck %s --check-prefix=REVERSE

func.func @main(%source: tensor<i32>, %tag: tensor<i32>, %comm: !comm.mpi.comm) -> tensor<4xf32> {
  %x = comm.mpi.recv %source, %tag, %comm : (tensor<i32>, tensor<i32>, !comm.mpi.comm) -> tensor<4xf32>
  return %x : tensor<4xf32>
}

// FORWARD-LABEL: func.func @main
// FORWARD-SAME: (%[[SOURCE:.+]]: tensor<i32>, %[[TAG:.+]]: tensor<i32>, %[[COMM:.+]]: !comm.mpi.comm) -> (tensor<4xf32>, tensor<4xf32>)
// FORWARD: %[[DX:.+]] = comm.mpi.recv %[[SOURCE]], %[[TAG]], %[[COMM]] : {{.*}}
// FORWARD: %[[X:.+]] = comm.mpi.recv %[[SOURCE]], %[[TAG]], %[[COMM]] : {{.*}}
// FORWARD: return %[[X]], %[[DX]] : tensor<4xf32>, tensor<4xf32>

// REVERSE-LABEL: func.func @main
// REVERSE-SAME: (%[[SOURCE:.+]]: tensor<i32>, %[[TAG:.+]]: tensor<i32>, %[[COMM:.+]]: !comm.mpi.comm, %[[DX:.+]]: tensor<4xf32>)
// REVERSE: %{{.+}} = comm.mpi.recv %[[SOURCE]], %[[TAG]], %[[COMM]] : {{.*}}
// REVERSE: comm.mpi.send %[[DX]], %[[SOURCE]], %[[TAG]], %[[COMM]] : {{.*}}
// REVERSE: return
