// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel,canonicalize)" | FileCheck %s

// Single launch records known_block_size from the constant thread dimensions.
module {
  llvm.func internal ptx_kernelcc @single(%ptr: !llvm.ptr<1>) {
    llvm.return
  }
  func.func @main(%in: tensor<1000xf32>) -> tensor<1000xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c1000 = stablehlo.constant dense<1000> : tensor<i64>
    %r = enzymexla.kernel_call @single blocks in (%c1, %c1, %c1) threads in (%c1000, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<1000xf32>) -> tensor<1000xf32>
    return %r : tensor<1000xf32>
  }
}

// CHECK-LABEL: gpu.module @gpumod_single
// CHECK:         gpu.func @single(%{{.+}}: !llvm.ptr<1>) kernel attributes {known_block_size = array<i32: 1000, 1, 1>}

// -----

// Repeated launches with different grid sizes but identical block sizes keep
// known_block_size.
module {
  llvm.func internal ptx_kernelcc @same_block(%ptr: !llvm.ptr<1>) {
    llvm.return
  }
  func.func @main(%in: tensor<64xf32>) -> tensor<64xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %c32 = stablehlo.constant dense<32> : tensor<i64>
    %r0 = enzymexla.kernel_call @same_block blocks in (%c1, %c1, %c1) threads in (%c32, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf32>) -> tensor<64xf32>
    %r1 = enzymexla.kernel_call @same_block blocks in (%c2, %c1, %c1) threads in (%c32, %c1, %c1) shmem=%c0 (%r0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf32>) -> tensor<64xf32>
    return %r1 : tensor<64xf32>
  }
}

// CHECK-LABEL: gpu.module @gpumod_same_block
// CHECK:         gpu.func @same_block(%{{.+}}: !llvm.ptr<1>) kernel attributes {known_block_size = array<i32: 32, 1, 1>}

// -----

// Launches with differing block sizes drop known_block_size and keep it dropped
// even if a later launch repeats a previous size.
module {
  llvm.func internal ptx_kernelcc @mixed_block(%ptr: !llvm.ptr<1>) {
    llvm.return
  }
  func.func @main(%in: tensor<64xf32>) -> tensor<64xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c32 = stablehlo.constant dense<32> : tensor<i64>
    %c64 = stablehlo.constant dense<64> : tensor<i64>
    %r0 = enzymexla.kernel_call @mixed_block blocks in (%c1, %c1, %c1) threads in (%c32, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf32>) -> tensor<64xf32>
    %r1 = enzymexla.kernel_call @mixed_block blocks in (%c1, %c1, %c1) threads in (%c64, %c1, %c1) shmem=%c0 (%r0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf32>) -> tensor<64xf32>
    %r2 = enzymexla.kernel_call @mixed_block blocks in (%c1, %c1, %c1) threads in (%c64, %c1, %c1) shmem=%c0 (%r1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf32>) -> tensor<64xf32>
    return %r2 : tensor<64xf32>
  }
}

// CHECK-LABEL: gpu.module @gpumod_mixed_block
// CHECK-NOT:     known_block_size
// CHECK:         gpu.func @mixed_block(%{{.+}}: !llvm.ptr<1>) kernel {
