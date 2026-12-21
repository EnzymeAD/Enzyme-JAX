// RUN: enzymexlamlir-opt %s --split-input-file --verify-diagnostics --pass-pipeline="builtin.module(lower-kernel{backend=cpu})"

// External kernel declaration cannot be cloned into a host wrapper.
module {
  llvm.func @ext_kern(!llvm.ptr<1>)

  func.func @negative_external_kernel(%in: tensor<16xi64>) -> tensor<16xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    // expected-error @below {{cannot lower external kernel function 'ext_kern'}}
    %res = enzymexla.kernel_call @ext_kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}

// -----

// Cluster launches with non-unit dimensions are unsupported on CPU.
module {
  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    llvm.return
  }

  func.func @negative_cluster_launch(%in: tensor<16xi64>) -> tensor<16xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    // expected-error @below {{CPU backend does not support cluster launches}}
    %res = enzymexla.kernel_call @kern clusters in (%c2, %c1, %c1) blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}

// -----

// Operand arity mismatch against the target kernel is diagnosed cleanly.
module {
  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    llvm.return
  }

  func.func @negative_arity_mismatch(%in0: tensor<16xi64>, %in1: tensor<16xi64>) -> tensor<16xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    // expected-error @below {{had 2 inputs whereas called kernel requires 1}}
    %res = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in0, %in1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>, tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}

// -----

// A `func.func` kernel returning a result is rejected on the CPU backend.
module {
  // expected-error @below {{expected kernel function with no results}}
  func.func private @ret_kern(%ptr: !llvm.ptr<1>) -> i32 {
    %zero = arith.constant 0 : i32
    return %zero : i32
  }

  func.func @negative_nonzero_result_kernel(%in: tensor<16xi64>) -> tensor<16xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %res = enzymexla.kernel_call @ret_kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}

// -----

// Non-constant launch dimensions are diagnosed with the failing operand name.
module {
  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    llvm.return
  }

  func.func @negative_non_constant_launch_dim(%in: tensor<16xi64>, %dyn: tensor<i64>) -> tensor<16xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    // expected-error @below {{expected constant scalar integer tensor for grid x}}
    %res = enzymexla.kernel_call @kern blocks in (%dyn, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}

// -----

// Non-constant shared memory size is diagnosed cleanly.
module {
  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    llvm.return
  }

  func.func @negative_non_constant_shmem(%in: tensor<16xi64>, %dyn: tensor<i64>) -> tensor<16xi64> {
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    // expected-error @below {{expected constant scalar integer tensor for shared memory size}}
    %res = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%dyn (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}

// -----

// Non-constant cluster dimensions are diagnosed with the failing operand name.
module {
  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    llvm.return
  }

  func.func @negative_non_constant_cluster_dim(%in: tensor<16xi64>, %dyn: tensor<i64>) -> tensor<16xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    // expected-error @below {{expected constant scalar integer tensor for cluster x}}
    %res = enzymexla.kernel_call @kern clusters in (%dyn, %c1, %c1) blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}
