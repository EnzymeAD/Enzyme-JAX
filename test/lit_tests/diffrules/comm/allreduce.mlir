// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_const mode=ForwardMode" --split-input-file --verify-diagnostics | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --split-input-file --verify-diagnostics | FileCheck %s --check-prefix=REVERSE

func.func @main(%x: tensor<4xf32>, %comm: !comm.mpi.comm) -> tensor<4xf32> {
  %y = comm.mpi.allreduce %x, #comm.mpi.op<MPI_SUM>, %comm : (tensor<4xf32>, !comm.mpi.comm) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// FORWARD-LABEL: func.func @main
// FORWARD-SAME: (%[[X:.+]]: tensor<4xf32>, %[[DX:.+]]: tensor<4xf32>, %[[COMM:.+]]: !comm.mpi.comm) -> (tensor<4xf32>, tensor<4xf32>)
// FORWARD: %[[DY:.+]] = comm.mpi.allreduce %[[DX]], <MPI_SUM>, %[[COMM]] : {{.*}}
// FORWARD: %[[Y:.+]] = comm.mpi.allreduce %[[X]], <MPI_SUM>, %[[COMM]] : {{.*}}
// FORWARD: return %[[Y]], %[[DY]] : tensor<4xf32>, tensor<4xf32>

// REVERSE-LABEL: func.func @main
// REVERSE-SAME: (%[[X:.+]]: tensor<4xf32>, %[[COMM:.+]]: !comm.mpi.comm, %[[DY:.+]]: tensor<4xf32>) -> tensor<4xf32>
// REVERSE: %{{.+}} = comm.mpi.allreduce %[[X]], <MPI_SUM>, %[[COMM]] : {{.*}}
// REVERSE: %[[DX:.+]] = comm.mpi.allreduce %[[DY]], <MPI_SUM>, %[[COMM]] : {{.*}}
// REVERSE: return %[[DX]] : tensor<4xf32>

// -----

func.func @main(%x: tensor<4xf32>, %comm: !comm.mpi.comm) -> tensor<4xf32> {
  // expected-error @+1 {{Unimplemented derivative for comm.mpi.allreduce with reduction operator MPI_MAX}}
  %y = comm.mpi.allreduce %x, #comm.mpi.op<MPI_MAX>, %comm : (tensor<4xf32>, !comm.mpi.comm) -> tensor<4xf32>
  return %y : tensor<4xf32>
}
