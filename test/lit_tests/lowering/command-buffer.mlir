// RUN: enzymexlamlir-opt %s --mark-jit-call-command-buffer-compatible | FileCheck %s --check-prefix=MARK
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(mark-jit-call-command-buffer-compatible,convert-polygeist-to-llvm{backend=cuda preserve-xla-funcs=true},lower-jit{jit=false})" | FileCheck %s --check-prefix=LOWER

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @kern(%arg0: !llvm.ptr<1>) kernel {
      gpu.return
    }
  }

  // Two launches chained on the stream of the call.
  func.func private @chained(%arg0: !llvm.ptr<1>) {
    %c1 = arith.constant 1 : i64
    %stream = "enzymexla.get_stream"() : () -> !gpu.async.token
    %0 = gpu.launch_func async [%stream] @kernels::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr<1>)
    %1 = gpu.launch_func async [%0] @kernels::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr<1>)
    return
  }

  // The first launch goes to the default stream.
  func.func private @default_stream(%arg0: !llvm.ptr<1>) {
    %c1 = arith.constant 1 : i64
    %stream = "enzymexla.get_stream"() : () -> !gpu.async.token
    gpu.launch_func @kernels::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr<1>)
    %0 = gpu.launch_func async [%stream] @kernels::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr<1>)
    return
  }

  // The grid size depends on memory.
  func.func private @host_load(%arg0: !llvm.ptr<1>) {
    %c1 = arith.constant 1 : i64
    %n = llvm.load %arg0 : !llvm.ptr<1> -> i64
    %stream = "enzymexla.get_stream"() : () -> !gpu.async.token
    %0 = gpu.launch_func async [%stream] @kernels::@kern blocks in (%n, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr<1>)
    return
  }

  llvm.func @opaque()
  func.func private @opaque_call(%arg0: !llvm.ptr<1>) {
    %c1 = arith.constant 1 : i64
    %stream = "enzymexla.get_stream"() : () -> !gpu.async.token
    llvm.call @opaque() : () -> ()
    %0 = gpu.launch_func async [%stream] @kernels::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr<1>)
    return
  }

  func.func private @returns_error(%arg0: !llvm.ptr<1>) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %stream = "enzymexla.get_stream"() : () -> !gpu.async.token
    %0 = gpu.launch_func async [%stream] @kernels::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr<1>)
    return %null : !llvm.ptr
  }

  func.func private @no_launch(%arg0: !llvm.ptr<1>) {
    return
  }

  func.func @main(%arg0: tensor<64xi64>) {
    enzymexla.jit_call @chained (%arg0) <{xla_side_effect_free}> : (tensor<64xi64>) -> ()
    // Same callee, but the call may have side effects XLA does not order.
    enzymexla.jit_call @chained (%arg0) : (tensor<64xi64>) -> ()
    enzymexla.jit_call @default_stream (%arg0) <{xla_side_effect_free}> : (tensor<64xi64>) -> ()
    enzymexla.jit_call @host_load (%arg0) <{xla_side_effect_free}> : (tensor<64xi64>) -> ()
    enzymexla.jit_call @opaque_call (%arg0) <{xla_side_effect_free}> : (tensor<64xi64>) -> ()
    enzymexla.jit_call @returns_error (%arg0) <{xla_side_effect_free}> : (tensor<64xi64>) -> ()
    enzymexla.jit_call @no_launch (%arg0) <{xla_side_effect_free}> : (tensor<64xi64>) -> ()
    return
  }
}

// MARK-LABEL: func.func @main(
// MARK-NEXT:    enzymexla.jit_call @chained {{.*}}enzymexla.command_buffer_compatible
// MARK-NOT:     command_buffer_compatible
// MARK:         return

// LOWER-LABEL: func.func @main(
// LOWER-NEXT:    stablehlo.custom_call @enzymexla_compile_gpu_with_command_buffer(
// LOWER-NEXT:    stablehlo.custom_call @enzymexla_compile_gpu(
// LOWER-NEXT:    stablehlo.custom_call @enzymexla_compile_gpu(
// LOWER-NEXT:    stablehlo.custom_call @enzymexla_compile_gpu(
// LOWER-NEXT:    stablehlo.custom_call @enzymexla_compile_gpu(
// LOWER-NEXT:    stablehlo.custom_call @enzymexla_compile_gpu_with_error(
// LOWER-NEXT:    stablehlo.custom_call @enzymexla_compile_cpu(
// LOWER-NEXT:    return
