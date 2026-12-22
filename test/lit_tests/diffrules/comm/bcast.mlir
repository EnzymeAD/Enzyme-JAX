// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_const,enzyme_const mode=ForwardMode" | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s --check-prefix=REVERSE

func.func @main(%x: tensor<4xf32>, %root: tensor<i32>, %comm: !comm.mpi.comm) -> tensor<4xf32> {
  %y = comm.mpi.bcast %x, %root, %comm : (tensor<4xf32>, tensor<i32>, !comm.mpi.comm) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// FORWARD-LABEL: func.func @main
// FORWARD-SAME: (%[[X:.+]]: tensor<4xf32>, %[[DX:.+]]: tensor<4xf32>, %[[ROOT:.+]]: tensor<i32>, %[[COMM:.+]]: !comm.mpi.comm) -> (tensor<4xf32>, tensor<4xf32>)
// FORWARD-DAG: %[[DY:.+]] = comm.mpi.bcast %[[DX]], %[[ROOT]], %[[COMM]] : {{.*}}
// FORWARD-DAG: %[[Y:.+]] = comm.mpi.bcast %[[X]], %[[ROOT]], %[[COMM]] : {{.*}}
// FORWARD: return %[[Y]], %[[DY]] : tensor<4xf32>, tensor<4xf32>

// REVERSE-LABEL: func.func @main
// REVERSE-SAME: (%[[X:.+]]: tensor<4xf32>, %[[ROOT:.+]]: tensor<i32>, %[[COMM:.+]]: !comm.mpi.comm, %[[DY:.+]]: tensor<4xf32>) -> tensor<4xf32>
// REVERSE: %{{.+}} = comm.mpi.bcast %[[X]], %[[ROOT]], %[[COMM]] : {{.*}}
// REVERSE: %[[DX:.+]] = comm.mpi.reduce %[[DY]], <MPI_SUM>, %[[ROOT]], %[[COMM]] : tensor<4xf32>
// REVERSE: return %[[DX]] : tensor<4xf32>
