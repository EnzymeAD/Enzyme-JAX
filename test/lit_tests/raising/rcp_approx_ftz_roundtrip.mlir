// RUN: enzymexlamlir-opt %s --libdevice-funcs-raise --enzyme --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --cse --convert-polygeist-to-llvm='backend=cuda' | FileCheck %s

// nvvm.rcp.approx.ftz.f survives raising, differentiation and lowering with
// its flushing of subnormals intact, in the primal and in the adjoint alike.

module attributes {gpu.container_module} {
  gpu.module @kernels {
    func.func private @rcp(%x: f32) -> f32 {
      %r = nvvm.rcp.approx.ftz.f %x : f32
      return %r : f32
    }

    func.func private @rcp_d(%x: f64) -> f64 {
      %r = llvm.call_intrinsic "llvm.nvvm.rcp.approx.ftz.d"(%x) : (f64) -> f64
      return %r : f64
    }

    func.func @drcp_d(%x: f64, %dr: f64) -> f64 {
      %dx = enzyme.autodiff @rcp_d(%x, %dr) <{
        activity = [#enzyme.activity<enzyme_active>],
        ret_activity = [#enzyme.activity<enzyme_activenoneed>]
      }> : (f64, f64) -> f64
      return %dx : f64
    }

    func.func @drcp(%x: f32, %dr: f32) -> f32 {
      %dx = enzyme.autodiff @rcp(%x, %dr) <{
        activity = [#enzyme.activity<enzyme_active>],
        ret_activity = [#enzyme.activity<enzyme_activenoneed>]
      }> : (f32, f32) -> f32
      return %dx : f32
    }
  }
}


// CHECK-LABEL: llvm.func @rcp(%arg0: f32) -> f32
// CHECK-NEXT:    %[[R:.+]] = nvvm.rcp.approx.ftz.f %arg0 : f32
// CHECK-NEXT:    llvm.return %[[R]] : f32

// CHECK-LABEL: llvm.func @rcp_d(%arg0: f64) -> f64
// CHECK-NEXT:    %[[R:.+]] = llvm.call_intrinsic "llvm.nvvm.rcp.approx.ftz.d"(%arg0) : (f64) -> f64
// CHECK-NEXT:    llvm.return %[[R]] : f64

// CHECK-LABEL: llvm.func @differcp_d(%arg0: f64, %arg1: f64) -> f64
// CHECK-NEXT:    %[[ZERO:.+]] = llvm.mlir.constant(0.000000e+00 : f64) : f64
// CHECK-NEXT:    %[[R:.+]] = llvm.call_intrinsic "llvm.nvvm.rcp.approx.ftz.d"(%arg0) : (f64) -> f64
// CHECK-NEXT:    %[[M:.+]] = llvm.fmul %arg1, %[[R]] fastmath<fast> : f64
// CHECK-NEXT:    %[[M2:.+]] = llvm.fmul %[[M]], %[[R]] fastmath<fast> : f64
// CHECK-NEXT:    %[[N:.+]] = llvm.fsub %[[ZERO]], %[[M2]] fastmath<fast> : f64
// CHECK-NEXT:    llvm.return %[[N]] : f64

// CHECK-LABEL: llvm.func @differcp(%arg0: f32, %arg1: f32) -> f32
// CHECK-NEXT:    %[[ZERO:.+]] = llvm.mlir.constant(0.000000e+00 : f32) : f32
// CHECK-NEXT:    %[[R:.+]] = nvvm.rcp.approx.ftz.f %arg0 : f32
// CHECK-NEXT:    %[[M:.+]] = llvm.fmul %arg1, %[[R]] fastmath<fast> : f32
// CHECK-NEXT:    %[[M2:.+]] = llvm.fmul %[[M]], %[[R]] fastmath<fast> : f32
// CHECK-NEXT:    %[[N:.+]] = llvm.fsub %[[ZERO]], %[[M2]] fastmath<fast> : f32
// CHECK-NEXT:    llvm.return %[[N]] : f32
