// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-polygeist-to-llvm{backend=cuda})" | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-polygeist-to-llvm{backend=rocm})" | FileCheck %s --check-prefix=ROCM
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-polygeist-to-llvm{backend=cuda})" | FileCheck %s --check-prefix=NOTRAP

// Stream creation, graph capture and device allocation return null if an
// error is pending or their own runtime call fails. Pending errors are kept,
// and errors of failed optional operations are cleared. Graph launch returns
// whether it submitted. Synchronization leaves its error for the program.

module {
  llvm.func @capture() {
    %s = enzymexla.gpu_stream_create : !llvm.ptr
    %synced = enzymexla.gpu_device_synchronize
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %nodes = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : index
    %none = arith.constant -1 : index
    %g = enzymexla.gpu_graph_capture %s : !llvm.ptr -> !llvm.ptr {
      enzymexla.gpu_capture_dependencies %s, %nodes [%none, %c0] : !llvm.ptr, !llvm.ptr
      enzymexla.gpu_capture_record %s, %nodes [%c0] : !llvm.ptr, !llvm.ptr
    }
    %launched = enzymexla.gpu_graph_launch %g, %s : !llvm.ptr, !llvm.ptr
    enzymexla.gpu_graph_destroy %g : !llvm.ptr
    enzymexla.gpu_stream_synchronize %s : !llvm.ptr
    enzymexla.gpu_stream_destroy %s : !llvm.ptr
    %c64 = arith.constant 64 : index
    %p = enzymexla.gpu_try_alloc %c64 : !llvm.ptr<1>
    llvm.return
  }
}

// NOTRAP-NOT: llvm.intr.trap

// CUDA-LABEL: llvm.func @capture()
// CUDA:         llvm.call @cudaPeekAtLastError() : () -> i32
// CUDA:         llvm.cond_br %{{.+}}, ^{{bb[0-9]+}}, ^[[TRY:bb[0-9]+]]
// CUDA:       ^[[TRY]]:
// CUDA:         llvm.store %{{[0-9]+}}, %[[SLOT:[0-9]+]] : !llvm.ptr, !llvm.ptr
// CUDA:         %[[ST:.+]] = llvm.call @cudaStreamCreateWithFlags(%[[SLOT]], %{{.+}}) : (!llvm.ptr, i32) -> i32
// CUDA:         %[[OK:.+]] = llvm.icmp "eq" %[[ST]], %{{.+}} : i32
// CUDA:         llvm.cond_br %[[OK]], ^[[GOT:bb[0-9]+]], ^[[LOST:bb[0-9]+]]
// CUDA:       ^[[GOT]]:
// CUDA-NEXT:    llvm.load %[[SLOT]] : !llvm.ptr -> !llvm.ptr
// CUDA:       ^[[LOST]]:
// CUDA-NEXT:    llvm.call @cudaGetLastError() : () -> i32
// CUDA:         llvm.call @cudaDeviceSynchronize() : () -> i32
// CUDA-NOT:     llvm.call @cudaGetLastError
// Run the region only after capture starts.
// CUDA:         llvm.call @cudaPeekAtLastError() : () -> i32
// CUDA:         %[[BEGIN:.+]] = llvm.call @cudaStreamBeginCapture(%{{.*}}, %{{.*}}) : (!llvm.ptr, i32) -> i32
// CUDA:         %[[BEGAN:.+]] = llvm.icmp "eq" %[[BEGIN]], %{{.+}} : i32
// CUDA:         llvm.cond_br %[[BEGAN]], ^[[REGION:bb[0-9]+]], ^{{bb[0-9]+}}
// CUDA:       ^[[REGION]]:
// A negative dependence id adds no node. Other ids must name recorded nodes.
// CUDA:         llvm.icmp "sge"
// CUDA:         llvm.select
// CUDA:         llvm.icmp "ne" %{{.+}}, %{{.+}} : !llvm.ptr
// CUDA:         llvm.call @cudaStreamUpdateCaptureDependencies(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i64, i32) -> i32
// A record stores null unless active capture reports exactly one node.
// CUDA:         llvm.call @cudaStreamGetCaptureInfo_v2(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
// CUDA:         llvm.select %{{.+}}, %{{.+}}, %{{.+}} : i1, !llvm.ptr
// CUDA:         llvm.call @cudaStreamEndCapture(%{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr) -> i32
// CUDA:         llvm.call @cudaGraphInstantiate(%{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i64) -> i32
// Discard a graph if dependency or node recording failed.
// CUDA:         llvm.call @cudaGraphExecDestroy(%{{.*}}) : (!llvm.ptr) -> i32
// CUDA:         llvm.call @cudaGraphDestroy(%{{.*}}) : (!llvm.ptr) -> i32
// CUDA:         llvm.call @cudaGetLastError() : () -> i32
// CUDA:         llvm.call @cudaPeekAtLastError() : () -> i32
// CUDA:         %[[LAUNCH_STATUS:.+]] = llvm.call @cudaGraphLaunch(%{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr) -> i32
// CUDA:         %[[LAUNCHED:.+]] = llvm.icmp "eq" %[[LAUNCH_STATUS]], %{{.+}} : i32
// CUDA:         %[[LAUNCH_FAILED:.+]] = llvm.xor %[[LAUNCHED]], %{{.+}} : i1
// CUDA:         llvm.cond_br %[[LAUNCH_FAILED]], ^[[CLEAR:bb[0-9]+]], ^{{bb[0-9]+}}
// CUDA:       ^[[CLEAR]]:
// CUDA-NEXT:    llvm.call @cudaGetLastError() : () -> i32
// CUDA:         llvm.call @cudaGraphExecDestroy(%{{.*}}) : (!llvm.ptr) -> i32
// CUDA:         llvm.call @cudaStreamSynchronize(%{{.*}}) : (!llvm.ptr) -> i32
// CUDA-NOT:     llvm.call @cudaGetLastError
// CUDA:         llvm.call @cudaStreamDestroy(%{{.*}}) : (!llvm.ptr) -> i32
// CUDA:         llvm.call @cudaPeekAtLastError() : () -> i32
// CUDA:         %[[M:.+]] = llvm.call @cudaMalloc(%{{.*}}, %{{.*}}) : (!llvm.ptr, i64) -> i32
// CUDA:         llvm.icmp "eq" %[[M]], %{{.+}} : i32
// CUDA:         llvm.call @cudaGetLastError() : () -> i32

// ROCM-LABEL: llvm.func @capture()
// ROCM:         llvm.call @hipPeekAtLastError
// ROCM:         llvm.call @hipStreamCreateWithFlags
// ROCM:         llvm.call @hipGetLastError
// ROCM:         llvm.call @hipDeviceSynchronize
// ROCM:         llvm.call @hipPeekAtLastError
// ROCM:         llvm.call @hipStreamBeginCapture
// ROCM:         llvm.call @hipStreamUpdateCaptureDependencies
// ROCM:         llvm.call @hipStreamGetCaptureInfo_v2
// ROCM:         llvm.call @hipStreamEndCapture
// ROCM:         llvm.call @hipGraphInstantiateWithFlags
// ROCM:         llvm.call @hipGraphExecDestroy
// ROCM:         llvm.call @hipGraphDestroy
// ROCM:         llvm.call @hipGetLastError
// ROCM:         llvm.call @hipPeekAtLastError
// ROCM:         llvm.call @hipGraphLaunch
// ROCM:         llvm.call @hipGetLastError
// ROCM:         llvm.call @hipGraphExecDestroy
// ROCM:         llvm.call @hipStreamSynchronize
// ROCM:         llvm.call @hipStreamDestroy
// ROCM:         llvm.call @hipPeekAtLastError
// ROCM:         llvm.call @hipMalloc
// ROCM:         llvm.call @hipGetLastError
