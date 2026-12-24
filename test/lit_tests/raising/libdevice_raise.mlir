// RUN: enzymexlamlir-opt --libdevice-funcs-raise %s | FileCheck %s

module {
  gpu.module @test_module_6 {
    llvm.func @__nv_fabsf(f32) -> f32
    llvm.func @__nv_fabs(f64) -> f64
    llvm.func @gpu_fabs(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.absf
      %0 = llvm.call @__nv_fabsf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_fabs(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_fabs(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_fabs(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_7 {
    llvm.func @__nv_cbrtf(f32) -> f32
    llvm.func @__nv_cbrt(f64) -> f64
    llvm.func @gpu_cbrt(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.cbrt
      %0 = llvm.call @__nv_cbrtf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_cbrt(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_cbrt(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_cbrt(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_8 {
    llvm.func @__nv_ceilf(f32) -> f32
    llvm.func @__nv_ceil(f64) -> f64
    llvm.func @gpu_ceil(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.ceil
      %0 = llvm.call @__nv_ceilf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_ceil(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_ceil(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_ceil(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_9 {
    llvm.func @__nv_floorf(f32) -> f32
    llvm.func @__nv_floor(f64) -> f64
    llvm.func @gpu_floor(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.floor
      %0 = llvm.call @__nv_floorf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_floor(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_floor(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_floor(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_10 {
    llvm.func @__nv_cosf(f32) -> f32
    llvm.func @__nv_cos(f64) -> f64
    llvm.func @__nv_fast_cosf(f32) -> f32
    llvm.func @gpu_cos(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-3: math.cos
      %0 = llvm.call @__nv_cosf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_cos(%arg1) : (f64) -> f64
      %2 = llvm.call @__nv_fast_cosf(%arg0) : (f32) -> f32
      %3 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32)>
      %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(f32, f64, f32)> 
      %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(f32, f64, f32)> 
      %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(f32, f64, f32)> 
      llvm.return %6 : !llvm.struct<(f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_cos(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_cos(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_11 {
    llvm.func @__nv_expf(f32) -> f32
    llvm.func @__nv_exp(f64) -> f64
    llvm.func @__nv_fast_expf(f32) -> f32
    llvm.func @gpu_exp(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-3: math.exp
      %0 = llvm.call @__nv_expf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_exp(%arg1) : (f64) -> f64
      %2 = llvm.call @__nv_fast_expf(%arg0) : (f32) -> f32
      %3 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32)>
      %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(f32, f64, f32)> 
      %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(f32, f64, f32)> 
      %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(f32, f64, f32)> 
      llvm.return %6 : !llvm.struct<(f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_exp(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_exp(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_12 {
    llvm.func @__nv_exp2f(f32) -> f32
    llvm.func @__nv_exp2(f64) -> f64
    llvm.func @gpu_exp2(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.exp2
      %0 = llvm.call @__nv_exp2f(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_exp2(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_exp2(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_exp2(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_13 {
    llvm.func @__nv_logf(f32) -> f32
    llvm.func @__nv_log(f64) -> f64
    llvm.func @__nv_fast_logf(f32) -> f32
    llvm.func @gpu_log(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-3: math.log
      %0 = llvm.call @__nv_logf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_log(%arg1) : (f64) -> f64
      %2 = llvm.call @__nv_fast_logf(%arg0) : (f32) -> f32
      %3 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32)>
      %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(f32, f64, f32)> 
      %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(f32, f64, f32)> 
      %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(f32, f64, f32)> 
      llvm.return %6 : !llvm.struct<(f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_log(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_log(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_14 {
    llvm.func @__nv_log10f(f32) -> f32
    llvm.func @__nv_log10(f64) -> f64
    llvm.func @__nv_fast_log10f(f32) -> f32
    llvm.func @gpu_log10(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-3: math.log10
      %0 = llvm.call @__nv_log10f(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_log10(%arg1) : (f64) -> f64
      %2 = llvm.call @__nv_fast_log10f(%arg0) : (f32) -> f32
      %3 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32)>
      %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(f32, f64, f32)> 
      %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(f32, f64, f32)> 
      %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(f32, f64, f32)> 
      llvm.return %6 : !llvm.struct<(f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_log10(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_log10(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_15 {
    llvm.func @__nv_log1pf(f32) -> f32
    llvm.func @__nv_log1p(f64) -> f64
    llvm.func @gpu_log1p(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.log1p
      %0 = llvm.call @__nv_log1pf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_log1p(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_log1p(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_log1p(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_16 {
    llvm.func @__nv_log2f(f32) -> f32
    llvm.func @__nv_log2(f64) -> f64
    llvm.func @__nv_fast_log2f(f32) -> f32
    llvm.func @gpu_log2(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-3: math.log2
      %0 = llvm.call @__nv_log2f(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_log2(%arg1) : (f64) -> f64
      %2 = llvm.call @__nv_fast_log2f(%arg0) : (f32) -> f32
      %3 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32)>
      %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(f32, f64, f32)> 
      %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(f32, f64, f32)> 
      %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(f32, f64, f32)> 
      llvm.return %6 : !llvm.struct<(f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_log2(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_log2(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_17 {
    llvm.func @__nv_sinf(f32) -> f32
    llvm.func @__nv_sin(f64) -> f64
    llvm.func @__nv_fast_sinf(f32) -> f32
    llvm.func @gpu_sin(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-3: math.sin
      %0 = llvm.call @__nv_sinf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_sin(%arg1) : (f64) -> f64
      %2 = llvm.call @__nv_fast_sinf(%arg0) : (f32) -> f32
      %3 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32)>
      %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(f32, f64, f32)> 
      %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(f32, f64, f32)> 
      %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(f32, f64, f32)> 
      llvm.return %6 : !llvm.struct<(f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_sin(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_sin(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_sinpi {
    llvm.func @__nv_sinpif(f32) -> f32
    llvm.func @__nv_sinpi(f64) -> f64
    llvm.func @__nv_cospif(f32) -> f32
    llvm.func @__nv_cospi(f64) -> f64
    llvm.func @__nv_sincospi(f64, !llvm.ptr, !llvm.ptr)
    // sinpi: r = x - 2 round(x / 2), reflected into [-1/2, 1/2], and a zero
    // with the sign of x at integers.
    // CHECK-LABEL: @gpu_sinpi_f64
    llvm.func @gpu_sinpi_f64(%arg0: f64) -> f64 {
      // CHECK-DAG: %[[HALF:.+]] = arith.constant 5.000000e-01 : f64
      // CHECK-DAG: %[[TWO:.+]] = arith.constant 2.000000e+00 : f64
      // CHECK-DAG: %[[ONE:.+]] = arith.constant 1.000000e+00 : f64
      // CHECK-DAG: arith.constant 0.000000e+00 : f64
      // CHECK-DAG: %[[PI:.+]] = arith.constant 3.1415926535897931 : f64
      // CHECK: %[[HX:.+]] = arith.mulf %arg0, %[[HALF]] : f64
      // CHECK: %[[N:.+]] = math.round %[[HX]] : f64
      // CHECK: %[[TWON:.+]] = arith.mulf %[[N]], %[[TWO]] : f64
      // CHECK: %[[R:.+]] = arith.subf %arg0, %[[TWON]] : f64
      // CHECK: %[[ABS:.+]] = math.absf %[[R]] : f64
      // CHECK: %[[GT:.+]] = arith.cmpf ogt, %[[ABS]], %{{.+}} : f64
      // CHECK: %[[SGN:.+]] = math.copysign %[[ONE]], %[[R]] : f64
      // CHECK: %[[REFL:.+]] = arith.subf %[[SGN]], %[[R]] : f64
      // CHECK: %[[T:.+]] = arith.select %[[GT]], %[[REFL]], %[[R]] : f64
      // CHECK: %[[ISINT:.+]] = arith.cmpf oeq, %[[T]], %{{.+}} : f64
      // CHECK: %[[SZERO:.+]] = math.copysign %{{.+}}, %arg0 : f64
      // CHECK: %[[PIT:.+]] = arith.mulf %[[T]], %[[PI]] : f64
      // CHECK: %[[SIN:.+]] = math.sin %[[PIT]] : f64
      // CHECK: %[[RES:.+]] = arith.select %[[ISINT]], %[[SZERO]], %[[SIN]] : f64
      // CHECK: llvm.return %[[RES]] : f64
      %0 = llvm.call @__nv_sinpi(%arg0) : (f64) -> f64
      llvm.return %0 : f64
    }
    // CHECK-LABEL: @gpu_sinpi_f32
    llvm.func @gpu_sinpi_f32(%arg0: f32) -> f32 {
      // CHECK-DAG: arith.constant 3.14159274 : f32
      // CHECK: math.round %{{.+}} : f32
      // CHECK: math.copysign
      // CHECK: math.sin %{{.+}} : f32
      // CHECK-NOT: llvm.call
      %0 = llvm.call @__nv_sinpif(%arg0) : (f32) -> f32
      llvm.return %0 : f32
    }
    // cospi: cos(pi r) as sin(pi (1/2 - |r|)).
    // CHECK-LABEL: @gpu_cospi_f64
    llvm.func @gpu_cospi_f64(%arg0: f64) -> f64 {
      // CHECK-DAG: %[[HALF:.+]] = arith.constant 5.000000e-01 : f64
      // CHECK-DAG: %[[TWO:.+]] = arith.constant 2.000000e+00 : f64
      // CHECK-DAG: %[[PI:.+]] = arith.constant 3.1415926535897931 : f64
      // CHECK: %[[HX:.+]] = arith.mulf %arg0, %[[HALF]] : f64
      // CHECK: %[[N:.+]] = math.round %[[HX]] : f64
      // CHECK: %[[TWON:.+]] = arith.mulf %[[N]], %[[TWO]] : f64
      // CHECK: %[[R:.+]] = arith.subf %arg0, %[[TWON]] : f64
      // CHECK: %[[ABS:.+]] = math.absf %[[R]] : f64
      // CHECK: %[[U:.+]] = arith.subf %{{.+}}, %[[ABS]] : f64
      // CHECK: %[[PIU:.+]] = arith.mulf %[[U]], %[[PI]] : f64
      // CHECK: %[[SIN:.+]] = math.sin %[[PIU]] : f64
      // CHECK: llvm.return %[[SIN]] : f64
      %0 = llvm.call @__nv_cospi(%arg0) : (f64) -> f64
      llvm.return %0 : f64
    }
    // CHECK-LABEL: @gpu_cospi_f32
    llvm.func @gpu_cospi_f32(%arg0: f32) -> f32 {
      // CHECK-DAG: arith.constant 3.14159274 : f32
      // CHECK: math.round %{{.+}} : f32
      // CHECK: math.sin %{{.+}} : f32
      // CHECK-NOT: llvm.call
      %0 = llvm.call @__nv_cospif(%arg0) : (f32) -> f32
      llvm.return %0 : f32
    }
    // sincospi stores both.
    // CHECK-LABEL: @gpu_sincospi_f64
    llvm.func @gpu_sincospi_f64(%arg0: f64, %s: !llvm.ptr, %c: !llvm.ptr) {
      // CHECK: arith.select
      // CHECK: math.sin
      // CHECK: %[[SIN:.+]] = arith.select
      // CHECK: %[[COS:.+]] = math.sin
      // CHECK: llvm.store %[[SIN]], %arg1 : f64, !llvm.ptr
      // CHECK: llvm.store %[[COS]], %arg2 : f64, !llvm.ptr
      // CHECK-NOT: llvm.call
      llvm.call @__nv_sincospi(%arg0, %s, %c) : (f64, !llvm.ptr, !llvm.ptr) -> ()
      llvm.return
    }
  }
  gpu.module @test_module_18 {
    llvm.func @__nv_tanf(f32) -> f32
    llvm.func @__nv_tan(f64) -> f64
    llvm.func @__nv_fast_tanf(f32) -> f32
    llvm.func @gpu_tan(%arg0: f16, %arg1: f32, %arg2: f64) -> !llvm.struct<(f16, f32, f64, f32)> attributes {llvm.emit_c_interface} {
      %0 = llvm.fpext %arg0 : f16 to f32
      // CHECK-COUNT-4: math.tan
      %1 = llvm.call @__nv_tanf(%0) : (f32) -> f32
      %2 = llvm.fptrunc %1 : f32 to f16
      %3 = llvm.call @__nv_tanf(%arg1) : (f32) -> f32
      %4 = llvm.call @__nv_tan(%arg2) : (f64) -> f64
      %5 = llvm.call @__nv_fast_tanf(%arg1) : (f32) -> f32
      %6 = llvm.mlir.undef : !llvm.struct<(f16, f32, f64, f32)>
      %7 = llvm.insertvalue %2, %6[0] : !llvm.struct<(f16, f32, f64, f32)> 
      %8 = llvm.insertvalue %3, %7[1] : !llvm.struct<(f16, f32, f64, f32)> 
      %9 = llvm.insertvalue %4, %8[2] : !llvm.struct<(f16, f32, f64, f32)> 
      %10 = llvm.insertvalue %5, %9[3] : !llvm.struct<(f16, f32, f64, f32)> 
      llvm.return %10 : !llvm.struct<(f16, f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_tan(%arg0: !llvm.ptr, %arg1: f16, %arg2: f32, %arg3: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_tan(%arg1, %arg2, %arg3) : (f16, f32, f64) -> !llvm.struct<(f16, f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f16, f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_19 {
    llvm.func @__nv_tanhf(f32) -> f32
    llvm.func @__nv_tanh(f64) -> f64
    llvm.func @gpu_tanh(%arg0: f16, %arg1: f32, %arg2: f64) -> !llvm.struct<(f16, f32, f64)> attributes {llvm.emit_c_interface} {
      %0 = llvm.fpext %arg0 : f16 to f32
      // CHECK-COUNT-3: math.tanh
      %1 = llvm.call @__nv_tanhf(%0) : (f32) -> f32
      %2 = llvm.fptrunc %1 : f32 to f16
      %3 = llvm.call @__nv_tanhf(%arg1) : (f32) -> f32
      %4 = llvm.call @__nv_tanh(%arg2) : (f64) -> f64
      %5 = llvm.mlir.undef : !llvm.struct<(f16, f32, f64)>
      %6 = llvm.insertvalue %2, %5[0] : !llvm.struct<(f16, f32, f64)> 
      %7 = llvm.insertvalue %3, %6[1] : !llvm.struct<(f16, f32, f64)> 
      %8 = llvm.insertvalue %4, %7[2] : !llvm.struct<(f16, f32, f64)> 
      llvm.return %8 : !llvm.struct<(f16, f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_tanh(%arg0: !llvm.ptr, %arg1: f16, %arg2: f32, %arg3: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_tanh(%arg1, %arg2, %arg3) : (f16, f32, f64) -> !llvm.struct<(f16, f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f16, f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_20 {
    llvm.func @__nv_rsqrtf(f32) -> f32
    llvm.func @__nv_rsqrt(f64) -> f64
    llvm.func @gpu_rsqrt(%arg0: f16, %arg1: f32, %arg2: f64) -> !llvm.struct<(f16, f32, f64)> attributes {llvm.emit_c_interface} {
      %0 = llvm.fpext %arg0 : f16 to f32
      // CHECK-COUNT-3: math.rsqrt
      %1 = llvm.call @__nv_rsqrtf(%0) : (f32) -> f32
      %2 = llvm.fptrunc %1 : f32 to f16
      %3 = llvm.call @__nv_rsqrtf(%arg1) : (f32) -> f32
      %4 = llvm.call @__nv_rsqrt(%arg2) : (f64) -> f64
      %5 = llvm.mlir.undef : !llvm.struct<(f16, f32, f64)>
      %6 = llvm.insertvalue %2, %5[0] : !llvm.struct<(f16, f32, f64)> 
      %7 = llvm.insertvalue %3, %6[1] : !llvm.struct<(f16, f32, f64)> 
      %8 = llvm.insertvalue %4, %7[2] : !llvm.struct<(f16, f32, f64)> 
      llvm.return %8 : !llvm.struct<(f16, f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_rsqrt(%arg0: !llvm.ptr, %arg1: f16, %arg2: f32, %arg3: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_rsqrt(%arg1, %arg2, %arg3) : (f16, f32, f64) -> !llvm.struct<(f16, f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f16, f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_21 {
    llvm.func @__nv_sqrtf(f32) -> f32
    llvm.func @__nv_sqrt(f64) -> f64
    llvm.func @gpu_sqrt(%arg0: f16, %arg1: f32, %arg2: f64) -> !llvm.struct<(f16, f32, f64)> attributes {llvm.emit_c_interface} {
      %0 = llvm.fpext %arg0 : f16 to f32
      // CHECK-COUNT-3: math.sqrt
      %1 = llvm.call @__nv_sqrtf(%0) : (f32) -> f32
      %2 = llvm.fptrunc %1 : f32 to f16
      %3 = llvm.call @__nv_sqrtf(%arg1) : (f32) -> f32
      %4 = llvm.call @__nv_sqrt(%arg2) : (f64) -> f64
      %5 = llvm.mlir.undef : !llvm.struct<(f16, f32, f64)>
      %6 = llvm.insertvalue %2, %5[0] : !llvm.struct<(f16, f32, f64)> 
      %7 = llvm.insertvalue %3, %6[1] : !llvm.struct<(f16, f32, f64)> 
      %8 = llvm.insertvalue %4, %7[2] : !llvm.struct<(f16, f32, f64)> 
      llvm.return %8 : !llvm.struct<(f16, f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_sqrt(%arg0: !llvm.ptr, %arg1: f16, %arg2: f32, %arg3: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_sqrt(%arg1, %arg2, %arg3) : (f16, f32, f64) -> !llvm.struct<(f16, f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f16, f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_22 {
    llvm.func @__nv_atanf(f32) -> f32
    llvm.func @__nv_atan(f64) -> f64
    llvm.func @gpu_atan(%arg0: f16, %arg1: f32, %arg2: f64) -> !llvm.struct<(f16, f32, f64)> attributes {llvm.emit_c_interface} {
      %0 = llvm.fpext %arg0 : f16 to f32
      // CHECK-COUNT-3: math.atan
      %1 = llvm.call @__nv_atanf(%0) : (f32) -> f32
      %2 = llvm.fptrunc %1 : f32 to f16
      %3 = llvm.call @__nv_atanf(%arg1) : (f32) -> f32
      %4 = llvm.call @__nv_atan(%arg2) : (f64) -> f64
      %5 = llvm.mlir.undef : !llvm.struct<(f16, f32, f64)>
      %6 = llvm.insertvalue %2, %5[0] : !llvm.struct<(f16, f32, f64)> 
      %7 = llvm.insertvalue %3, %6[1] : !llvm.struct<(f16, f32, f64)> 
      %8 = llvm.insertvalue %4, %7[2] : !llvm.struct<(f16, f32, f64)> 
      llvm.return %8 : !llvm.struct<(f16, f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_atan(%arg0: !llvm.ptr, %arg1: f16, %arg2: f32, %arg3: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_atan(%arg1, %arg2, %arg3) : (f16, f32, f64) -> !llvm.struct<(f16, f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f16, f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_23 {
    llvm.func @__nv_atan2f(f32, f32) -> f32
    llvm.func @__nv_atan2(f64, f64) -> f64
    llvm.func @gpu_atan2(%arg0: f16, %arg1: f32, %arg2: f64) -> !llvm.struct<(f16, f32, f64)> attributes {llvm.emit_c_interface} {
      %0 = llvm.fpext %arg0 : f16 to f32
      %1 = llvm.fpext %arg0 : f16 to f32
      // CHECK-COUNT-3: math.atan2
      %2 = llvm.call @__nv_atan2f(%0, %1) : (f32, f32) -> f32
      %3 = llvm.fptrunc %2 : f32 to f16
      %4 = llvm.call @__nv_atan2f(%arg1, %arg1) : (f32, f32) -> f32
      %5 = llvm.call @__nv_atan2(%arg2, %arg2) : (f64, f64) -> f64
      %6 = llvm.mlir.undef : !llvm.struct<(f16, f32, f64)>
      %7 = llvm.insertvalue %3, %6[0] : !llvm.struct<(f16, f32, f64)> 
      %8 = llvm.insertvalue %4, %7[1] : !llvm.struct<(f16, f32, f64)> 
      %9 = llvm.insertvalue %5, %8[2] : !llvm.struct<(f16, f32, f64)> 
      llvm.return %9 : !llvm.struct<(f16, f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_atan2(%arg0: !llvm.ptr, %arg1: f16, %arg2: f32, %arg3: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_atan2(%arg1, %arg2, %arg3) : (f16, f32, f64) -> !llvm.struct<(f16, f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f16, f32, f64)>, !llvm.ptr
      llvm.return
    }
  }

  gpu.module @test_module_25 {
    llvm.func @__nv_expm1f(f32) -> f32
    llvm.func @__nv_expm1(f64) -> f64
    llvm.func @gpu_expm1(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.expm1
      %0 = llvm.call @__nv_expm1f(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_expm1(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_expm1(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_expm1(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_26 {
    llvm.func @__nv_powf(f32, f32) -> f32
    llvm.func @__nv_pow(f64, f64) -> f64
    llvm.func @__nv_fast_powf(f32, f32) -> f32
    llvm.func @gpu_pow(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-3: math.powf
      %0 = llvm.call @__nv_powf(%arg0, %arg0) : (f32, f32) -> f32
      %1 = llvm.call @__nv_pow(%arg1, %arg1) : (f64, f64) -> f64
      %2 = llvm.call @__nv_fast_powf(%arg0, %arg0) : (f32, f32) -> f32
      %3 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32)>
      %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(f32, f64, f32)> 
      %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(f32, f64, f32)> 
      %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(f32, f64, f32)> 
      llvm.return %6 : !llvm.struct<(f32, f64, f32)>
    }
    llvm.func @_mlir_ciface_gpu_pow(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_pow(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64, f32)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64, f32)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_31 {
    llvm.func @__nv_fmodf(f32, f32) -> f32
    llvm.func @__nv_fmod(f64, f64) -> f64
    llvm.func @gpu_fmod(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: arith.remf
      %0 = llvm.call @__nv_fmodf(%arg0, %arg0) : (f32, f32) -> f32
      %1 = llvm.call @__nv_fmod(%arg1, %arg1) : (f64, f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_fmod(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_fmod(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_32 {
    llvm.func @__nv_erff(f32) -> f32
    llvm.func @__nv_erf(f64) -> f64
    llvm.func @gpu_erf(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.erf
      %0 = llvm.call @__nv_erff(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_erf(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_erf(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_erf(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_35 {
    llvm.func @__nv_acosf(f32) -> f32
    llvm.func @__nv_acos(f64) -> f64
    llvm.func @gpu_acos(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.acos
      %0 = llvm.call @__nv_acosf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_acos(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_acos(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_acos(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_36 {
    llvm.func @__nv_acoshf(f32) -> f32
    llvm.func @__nv_acosh(f64) -> f64
    llvm.func @gpu_acosh(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.acosh
      %0 = llvm.call @__nv_acoshf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_acosh(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_acosh(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_acosh(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_37 {
    llvm.func @__nv_asinf(f32) -> f32
    llvm.func @__nv_asin(f64) -> f64
    llvm.func @gpu_asin(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.asin
      %0 = llvm.call @__nv_asinf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_asin(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_asin(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_asin(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_38 {
    llvm.func @__nv_asinhf(f32) -> f32
    llvm.func @__nv_asinh(f64) -> f64
    llvm.func @gpu_asinh(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.asinh
      %0 = llvm.call @__nv_asinhf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_asinh(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_asinh(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_asinh(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_39 {
    llvm.func @__nv_atanhf(f32) -> f32
    llvm.func @__nv_atanh(f64) -> f64
    llvm.func @gpu_atanh(%arg0: f16, %arg1: f32, %arg2: f64) -> !llvm.struct<(f16, f32, f64)> attributes {llvm.emit_c_interface} {
      %0 = llvm.fpext %arg0 : f16 to f32
      // CHECK-COUNT-3: math.atanh
      %1 = llvm.call @__nv_atanhf(%0) : (f32) -> f32
      %2 = llvm.fptrunc %1 : f32 to f16
      %3 = llvm.call @__nv_atanhf(%arg1) : (f32) -> f32
      %4 = llvm.call @__nv_atanh(%arg2) : (f64) -> f64
      %5 = llvm.mlir.undef : !llvm.struct<(f16, f32, f64)>
      %6 = llvm.insertvalue %2, %5[0] : !llvm.struct<(f16, f32, f64)> 
      %7 = llvm.insertvalue %3, %6[1] : !llvm.struct<(f16, f32, f64)> 
      %8 = llvm.insertvalue %4, %7[2] : !llvm.struct<(f16, f32, f64)> 
      llvm.return %8 : !llvm.struct<(f16, f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_atanh(%arg0: !llvm.ptr, %arg1: f16, %arg2: f32, %arg3: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_atanh(%arg1, %arg2, %arg3) : (f16, f32, f64) -> !llvm.struct<(f16, f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f16, f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_40 {
    llvm.func @__nv_copysignf(f32, f32) -> f32
    llvm.func @__nv_copysign(f64, f64) -> f64
    llvm.func @gpu_copysign(%arg0: f32, %arg1: f64, %arg2: f32, %arg3: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.copysign
      %0 = llvm.call @__nv_copysignf(%arg0, %arg2) : (f32, f32) -> f32
      %1 = llvm.call @__nv_copysign(%arg1, %arg3) : (f64, f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_copysign(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64, %arg3: f32, %arg4: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_copysign(%arg1, %arg2, %arg3, %arg4) : (f32, f64, f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_41 {
    llvm.func @__nv_coshf(f32) -> f32
    llvm.func @__nv_cosh(f64) -> f64
    llvm.func @gpu_cosh(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.cosh
      %0 = llvm.call @__nv_coshf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_cosh(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_cosh(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_cosh(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_42 {
    llvm.func @__nv_fmaf(f32, f32, f32) -> f32
    llvm.func @__nv_fma(f64, f64, f64) -> f64
    llvm.func @gpu_fma(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.fma
      %0 = llvm.call @__nv_fmaf(%arg0, %arg0, %arg0) : (f32, f32, f32) -> f32
      %1 = llvm.call @__nv_fma(%arg1, %arg1, %arg1) : (f64, f64, f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_fma(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_fma(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_43 {
    llvm.func @__nv_roundf(f32) -> f32
    llvm.func @__nv_round(f64) -> f64
    llvm.func @gpu_round(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.round
      %0 = llvm.call @__nv_roundf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_round(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_round(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_round(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_44 {
    llvm.func @__nv_rintf(f32) -> f32
    llvm.func @__nv_rint(f64) -> f64
    llvm.func @gpu_roundeven(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
     // CHECK-COUNT-2: math.roundeven  
      %0 = llvm.call @__nv_rintf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_rint(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_roundeven(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_roundeven(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_45 {
    llvm.func @__nv_sinhf(f32) -> f32
    llvm.func @__nv_sinh(f64) -> f64
    llvm.func @gpu_sinh(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.sinh
      %0 = llvm.call @__nv_sinhf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_sinh(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_sinh(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_sinh(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }

  gpu.module @test_module_46 {
    llvm.func @__nv_powif(f32, i32) -> f32
    llvm.func @__nv_powi(f64, i32) -> f64
    llvm.func @gpu_powi(%arg0: f32, %arg1: f64, %arg2: i32) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.fpowi
      %0 = llvm.call @__nv_powif(%arg0, %arg2) : (f32, i32) -> f32
      %1 = llvm.call @__nv_powi(%arg1, %arg2) : (f64, i32) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)> 
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)> 
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_powi(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64, %arg3: i32) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_powi(%arg1, %arg2, %arg3) : (f32, f64, i32) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }

  gpu.module @test_module_47 {
    llvm.func @__nv_abs(i32) -> i32
    llvm.func @__nv_llabs(i64) -> i64
    llvm.func @gpu_abs(%arg0: i32) -> i32 attributes {llvm.emit_c_interface} {
      // CHECK: math.absi
      %0 = llvm.call @__nv_abs(%arg0) : (i32) -> i32
      llvm.return %0 : i32
    }
    llvm.func @gpu_llabs(%arg0: i64) -> i64 attributes {llvm.emit_c_interface} {
      // CHECK: math.absi
      %0 = llvm.call @__nv_llabs(%arg0) : (i64) -> i64
      llvm.return %0 : i64
    }

  llvm.func local_unnamed_addr @__nv_fmax(f64, f64) -> f64
  llvm.func local_unnamed_addr @__nv_isnand(f64) -> i32
  llvm.func local_unnamed_addr @__nv_isfinited(f64) -> i32
  llvm.func local_unnamed_addr @__nv_fmin(f64, f64) -> f64
    llvm.func @gpu_fmax(%arg0: f64, %arg1 : f64) -> f64 {
      // CHECK: arith.maxnumf
      %0 = llvm.call @__nv_fmax(%arg0, %arg1) : (f64, f64) -> f64
      llvm.return %0 : f64
    }
    llvm.func @gpu_fmin(%arg0: f64, %arg1 : f64) -> f64 {
      // CHECK: arith.minnumf
      %0 = llvm.call @__nv_fmin(%arg0, %arg1) : (f64, f64) -> f64
      llvm.return %0 : f64
    }
    llvm.func @gpu_isnan(%arg0: f64) -> i32 {
      // CHECK: math.isnan
      %0 = llvm.call @__nv_isnand(%arg0) : (f64) -> i32
      llvm.return %0 : i32
    }
    llvm.func @gpu_isfinite(%arg0: f64) -> i32 {
      // CHECK: math.isfinite
      %0 = llvm.call @__nv_isfinited(%arg0) : (f64) -> i32
      llvm.return %0 : i32
    }
    llvm.func @_mlir_ciface_gpu_abs(%arg0 : !llvm.ptr, %arg1: i32) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_abs(%arg1) : (i32) -> i32
      llvm.store %0, %arg0 : i32, !llvm.ptr
      llvm.return
    }
  }

  gpu.module @test_module_48 {
    llvm.func @__nv_clz(i32) -> i32
    llvm.func @__nv_clzll(i64) -> i32
    // CHECK-LABEL: @gpu_clz
    llvm.func @gpu_clz(%arg0: i32) -> i32 {
      // CHECK: math.ctlz
      %0 = llvm.call @__nv_clz(%arg0) : (i32) -> i32
      llvm.return %0 : i32
    }

    // CHECK-LABEL: @gpu_clzll
    llvm.func @gpu_clzll(%arg0: i64) -> i32 {
      // CHECK: math.ctlz
      // CHECK: arith.trunci
      %0 = llvm.call @__nv_clzll(%arg0): (i64) -> i32
      llvm.return %0 : i32
    }
  }

  gpu.module @test_module_49 {
    llvm.func @__nv_popc(i32) -> i32
    llvm.func @__nv_popcll(i64) -> i32
    // CHECK-LABEL: @gpu_popc
    llvm.func @gpu_popc(%arg0: i32) -> i32 {
      // CHECK: math.ctpop
      %0 = llvm.call @__nv_popc(%arg0) : (i32) -> i32
      llvm.return %0 : i32
    }

    // CHECK-LABEL: @gpu_popcll
    llvm.func @gpu_popcll(%arg0: i64) -> i32 {
      // CHECK: math.ctpop
      // CHECK: arith.trunci
      %0 = llvm.call @__nv_popcll(%arg0): (i64) -> i32
      llvm.return %0 : i32
    }
  }

  gpu.module @test_module_50 {
    // CHECK-LABEL: @llvm_ctlz32
    llvm.func @llvm_ctlz32(%arg0: i32) -> i32 {
      // CHECK: math.ctlz
      %0 = "llvm.intr.ctlz"(%arg0) {is_zero_poison = false} : (i32) -> i32
      llvm.return %0 : i32
    }
    // CHECK-LABEL: @llvm_ctlz64
    llvm.func @llvm_ctlz64(%arg0: i64) -> i64 {
      // CHECK: math.ctlz
      %0 = "llvm.intr.ctlz"(%arg0) {is_zero_poison = false} : (i64) -> i64
      llvm.return %0 : i64
    }
    // CHECK-LABEL: @llvm_cttz32
    llvm.func @llvm_cttz32(%arg0: i32) -> i32 {
      // CHECK: math.cttz
      %0 = "llvm.intr.cttz"(%arg0) {is_zero_poison = false} : (i32) -> i32
      llvm.return %0 : i32
    }
    // CHECK-LABEL: @llvm_cttz64
    llvm.func @llvm_cttz64(%arg0: i64) -> i64 {
      // CHECK: math.cttz
      %0 = "llvm.intr.cttz"(%arg0) {is_zero_poison = false} : (i64) -> i64
      llvm.return %0 : i64
    }
    // CHECK-LABEL: @llvm_ctpop32
    llvm.func @llvm_ctpop32(%arg0: i32) -> i32 {
      // CHECK: math.ctpop
      %0 = "llvm.intr.ctpop"(%arg0) {is_zero_poison = false} : (i32) -> i32
      llvm.return %0 : i32
    }
    // CHECK-LABEL: @llvm_ctpop64
    llvm.func @llvm_ctpop64(%arg0: i64) -> i64 {
      // CHECK: math.ctpop
      %0 = "llvm.intr.ctpop"(%arg0) {is_zero_poison = false} : (i64) -> i64
      llvm.return %0 : i64
    }
  }

  gpu.module @test_module_51 {
    llvm.func @__half2float(f16) -> f32
    llvm.func @__bfloat162float(bf16) -> f32
    llvm.func @__float2bfloat16(f32) -> bf16

    // CHECK-LABEL: @gpu_half2float
    llvm.func @gpu_half2float(%arg0: f16) -> f32 {
      // CHECK: arith.extf %arg0 : f16 to f32
      %0 = llvm.call @__half2float(%arg0) : (f16) -> f32
      llvm.return %0 : f32
    }

    // CHECK-LABEL: @gpu_bfloat162float
    llvm.func @gpu_bfloat162float(%arg0: bf16) -> f32 {
      // CHECK: arith.extf %arg0 : bf16 to f32
      %0 = llvm.call @__bfloat162float(%arg0) : (bf16) -> f32
      llvm.return %0 : f32
    }

    // CHECK-LABEL: @gpu_float2bfloat16
    llvm.func @gpu_float2bfloat16(%arg0: f32) -> bf16 {
      // CHECK: arith.truncf %arg0 : f32 to bf16
      %0 = llvm.call @__float2bfloat16(%arg0) : (f32) -> bf16
      llvm.return %0 : bf16
    }
  }

  gpu.module @test_module_52 {
    llvm.func @__half2float(i16) -> f32
    llvm.func @__bfloat162float(i16) -> f32
    llvm.func @__float2bfloat16(f32) -> i16

    // CHECK-LABEL: @gpu_half2float_i16
    llvm.func @gpu_half2float_i16(%arg0: i16) -> f32 {
      // CHECK: %[[BC:.*]] = arith.bitcast %arg0 : i16 to f16
      // CHECK: arith.extf %[[BC]] : f16 to f32
      %0 = llvm.call @__half2float(%arg0) : (i16) -> f32
      llvm.return %0 : f32
    }

    // CHECK-LABEL: @gpu_bfloat162float_i16
    llvm.func @gpu_bfloat162float_i16(%arg0: i16) -> f32 {
      // CHECK: %[[BC:.*]] = arith.bitcast %arg0 : i16 to bf16
      // CHECK: arith.extf %[[BC]] : bf16 to f32
      %0 = llvm.call @__bfloat162float(%arg0) : (i16) -> f32
      llvm.return %0 : f32
    }

    // CHECK-LABEL: @gpu_float2bfloat16_i16
    llvm.func @gpu_float2bfloat16_i16(%arg0: f32) -> i16 {
      // CHECK: %[[TRUNC:.*]] = arith.truncf %arg0 : f32 to bf16
      // CHECK: arith.bitcast %[[TRUNC]] : bf16 to i16
      %0 = llvm.call @__float2bfloat16(%arg0) : (f32) -> i16
      llvm.return %0 : i16
    }
  }

  gpu.module @test_module_53 {
    llvm.func @__half2float(!llvm.ptr) -> f32
    llvm.func @__bfloat162float(!llvm.ptr) -> f32

    // CHECK-LABEL: @gpu_half2float_ptr
    llvm.func @gpu_half2float_ptr(%arg0: !llvm.ptr) -> f32 {
      // CHECK: %[[LOAD:.*]] = llvm.load %arg0 : !llvm.ptr -> f16
      // CHECK: arith.extf %[[LOAD]] : f16 to f32
      %0 = llvm.call @__half2float(%arg0) : (!llvm.ptr) -> f32
      llvm.return %0 : f32
    }

    // CHECK-LABEL: @gpu_bfloat162float_ptr
    llvm.func @gpu_bfloat162float_ptr(%arg0: !llvm.ptr) -> f32 {
      // CHECK: %[[LOAD:.*]] = llvm.load %arg0 : !llvm.ptr -> bf16
      // CHECK: arith.extf %[[LOAD]] : bf16 to f32
      %0 = llvm.call @__bfloat162float(%arg0) : (!llvm.ptr) -> f32
      llvm.return %0 : f32
    }

  }

  gpu.module @test_module_54 {
    llvm.func @__half2float(!llvm.struct<(i16)>) -> f32
    llvm.func @__bfloat162float(!llvm.struct<(i16)>) -> f32

    // CHECK-LABEL: @gpu_half2float_struct
    llvm.func @gpu_half2float_struct(%arg0: !llvm.struct<(i16)>) -> f32 {
      // CHECK: %[[EXT:.*]] = llvm.extractvalue %arg0[0] : !llvm.struct<(i16)>
      // CHECK: %[[BC:.*]] = arith.bitcast %[[EXT]] : i16 to f16
      // CHECK: arith.extf %[[BC]] : f16 to f32
      %0 = llvm.call @__half2float(%arg0) : (!llvm.struct<(i16)>) -> f32
      llvm.return %0 : f32
    }

    // CHECK-LABEL: @gpu_bfloat162float_struct
    llvm.func @gpu_bfloat162float_struct(%arg0: !llvm.struct<(i16)>) -> f32 {
      // CHECK: %[[EXT:.*]] = llvm.extractvalue %arg0[0] : !llvm.struct<(i16)>
      // CHECK: %[[BC:.*]] = arith.bitcast %[[EXT]] : i16 to bf16
      // CHECK: arith.extf %[[BC]] : bf16 to f32
      %0 = llvm.call @__bfloat162float(%arg0) : (!llvm.struct<(i16)>) -> f32
      llvm.return %0 : f32
    }
  }

  gpu.module @test_module_half_math {
    llvm.func @_ZL12__float2halff(f32) -> i16
    llvm.func @_ZL4hlog6__half(i16) -> i16
    llvm.func @_ZL6__hdiv6__halfS_(i16, i16) -> i16
    llvm.func @_ZL12__half2float6__half(i16) -> f32
    llvm.func @_ZL6__habs6__half(i16) -> i16
    llvm.func @_ZL5__hlt6__halfS_(i16, i16) -> i1
    llvm.func @_ZL6__hmul6__halfS_(i16, i16) -> i16
    llvm.func @_ZL6__hadd6__halfS_(i16, i16) -> i16
    llvm.func @_ZL5hsqrt6__half(i16) -> i16
    llvm.func @_ZL6__hsub6__halfS_(i16, i16) -> i16
    llvm.func @_ZL4hexp6__half(i16) -> i16
    llvm.func @_ZL6__hneg6__half(i16) -> i16

    llvm.func @gpu_half_math(%arg0: i16, %arg1: i16, %argf: f32) -> !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)> {
      // CHECK-LABEL: @gpu_half_math
      // CHECK: arith.truncf
      // CHECK: math.log
      // CHECK: arith.divf
      // CHECK: arith.extf
      // CHECK: math.absf
      // CHECK: arith.cmpf olt
      // CHECK: arith.mulf
      // CHECK: arith.addf
      // CHECK: math.sqrt
      // CHECK: arith.subf
      // CHECK: math.exp
      // CHECK: arith.negf
      %0 = llvm.call @_ZL12__float2halff(%argf) : (f32) -> i16
      %1 = llvm.call @_ZL4hlog6__half(%arg0) : (i16) -> i16
      %2 = llvm.call @_ZL6__hdiv6__halfS_(%arg0, %arg0) : (i16, i16) -> i16
      %3 = llvm.call @_ZL12__half2float6__half(%arg0) : (i16) -> f32
      %4 = llvm.call @_ZL6__habs6__half(%arg0) : (i16) -> i16
      %5 = llvm.call @_ZL5__hlt6__halfS_(%arg0, %arg1) : (i16, i16) -> i1
      %6 = llvm.call @_ZL6__hmul6__halfS_(%arg0, %arg1) : (i16, i16) -> i16
      %7 = llvm.call @_ZL6__hadd6__halfS_(%arg0, %arg1) : (i16, i16) -> i16
      %8 = llvm.call @_ZL5hsqrt6__half(%arg0) : (i16) -> i16
      %9 = llvm.call @_ZL6__hsub6__halfS_(%arg0, %arg1) : (i16, i16) -> i16
      %10 = llvm.call @_ZL4hexp6__half(%arg0) : (i16) -> i16
      %11 = llvm.call @_ZL6__hneg6__half(%arg0) : (i16) -> i16

      %s0 = llvm.mlir.undef : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s1 = llvm.insertvalue %0, %s0[0] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s2 = llvm.insertvalue %1, %s1[1] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s3 = llvm.insertvalue %2, %s2[2] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s4 = llvm.insertvalue %3, %s3[3] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s5 = llvm.insertvalue %4, %s4[4] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s6 = llvm.insertvalue %5, %s5[5] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s7 = llvm.insertvalue %6, %s6[6] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s8 = llvm.insertvalue %7, %s7[7] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s9 = llvm.insertvalue %8, %s8[8] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s10 = llvm.insertvalue %9, %s9[9] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s11 = llvm.insertvalue %10, %s10[10] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
      %s12 = llvm.insertvalue %11, %s11[11] : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>

      llvm.return %s12 : !llvm.struct<(i16, i16, i16, f32, i16, i1, i16, i16, i16, i16, i16, i16)>
    }
  }

  gpu.module @test_module_bfloat16_math {
    llvm.func @_ZL16__float2bfloat16f(f32) -> !llvm.struct<(i16)>
    llvm.func @_ZL32__internal_device_bfloat162floatt(i16) -> f32
    llvm.func @_ZL22__internal_device_hdiv13__nv_bfloat16S_(!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
    llvm.func @_ZL27__internal_sm80_device_hmul13__nv_bfloat16S_(!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
    llvm.func @_ZL6__hadd13__nv_bfloat16S_(!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
    llvm.func @_ZL27__internal_sm80_device_hsub13__nv_bfloat16S_(!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
    llvm.func @_ZL22__internal_device_hneg13__nv_bfloat16(!llvm.ptr) -> !llvm.struct<(i16)>

    // CHECK-LABEL: @gpu_float2bfloat16
    llvm.func @gpu_float2bfloat16(%arg0: f32) -> !llvm.struct<(i16)> {
      // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i16)>
      // CHECK: %[[TRUNC:.*]] = arith.truncf %arg0 : f32 to bf16
      // CHECK: %[[BC:.*]] = arith.bitcast %[[TRUNC]] : bf16 to i16
      // CHECK: %[[IN:.*]] = llvm.insertvalue %[[BC]], %[[UNDEF]][0] : !llvm.struct<(i16)> 
      %0 = llvm.call @_ZL16__float2bfloat16f(%arg0) : (f32) -> !llvm.struct<(i16)>
      llvm.return %0 : !llvm.struct<(i16)>
    }

    // CHECK-LABEL: @gpu_bfloat162float
    llvm.func @gpu_bfloat162float(%arg0: i16) -> f32 {
      // CHECK: %[[BC:.*]] = arith.bitcast %arg0 : i16 to bf16
      // CHECK: arith.extf %[[BC]] : bf16 to f32
      %0 = llvm.call @_ZL32__internal_device_bfloat162floatt(%arg0) : (i16) -> f32
      llvm.return %0 : f32
    }

    // CHECK-LABEL: @gpu_bfloat16_add
    llvm.func @gpu_bfloat16_add(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> !llvm.struct<(i16)> {
      // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i16)>
      // CHECK: %[[LOAD0:.*]] = llvm.load %arg0 : !llvm.ptr -> bf16
      // CHECK: %[[LOAD1:.*]] = llvm.load %arg1 : !llvm.ptr -> bf16
      // CHECK: %[[ADD:.*]] = arith.addf %[[LOAD0]], %[[LOAD1]] : bf16
      // CHECK: %[[BC:.*]] = arith.bitcast %[[ADD]] : bf16 to i16
      // CHECK: %[[IN:.*]] = llvm.insertvalue %[[BC]], %[[UNDEF]][0] : !llvm.struct<(i16)> 
      %0 = llvm.call @_ZL6__hadd13__nv_bfloat16S_(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
      llvm.return %0 : !llvm.struct<(i16)>
    }

    // CHECK-LABEL: @gpu_bfloat16_mul
    llvm.func @gpu_bfloat16_mul(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> !llvm.struct<(i16)> {
      // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i16)>
      // CHECK: %[[LOAD0:.*]] = llvm.load %arg0 : !llvm.ptr -> bf16
      // CHECK: %[[LOAD1:.*]] = llvm.load %arg1 : !llvm.ptr -> bf16
      // CHECK: %[[MUL:.*]] = arith.mulf %[[LOAD0]], %[[LOAD1]] : bf16
      // CHECK: %[[BC:.*]] = arith.bitcast %[[MUL]] : bf16 to i16
      // CHECK: %[[IN:.*]] = llvm.insertvalue %[[BC]], %[[UNDEF]][0] : !llvm.struct<(i16)> 
      %0 = llvm.call @_ZL27__internal_sm80_device_hmul13__nv_bfloat16S_(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
      llvm.return %0 : !llvm.struct<(i16)>
    }

    // CHECK-LABEL: @gpu_bfloat16_div
    llvm.func @gpu_bfloat16_div(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> !llvm.struct<(i16)> {
      // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i16)>
      // CHECK: %[[LOAD0:.*]] = llvm.load %arg0 : !llvm.ptr -> bf16
      // CHECK: %[[LOAD1:.*]] = llvm.load %arg1 : !llvm.ptr -> bf16
      // CHECK: %[[DIV:.*]] = arith.divf %[[LOAD0]], %[[LOAD1]] : bf16
      // CHECK: %[[BC:.*]] = arith.bitcast %[[DIV]] : bf16 to i16
      // CHECK: %[[IN:.*]] = llvm.insertvalue %[[BC]], %[[UNDEF]][0] : !llvm.struct<(i16)> 
      %0 = llvm.call @_ZL22__internal_device_hdiv13__nv_bfloat16S_(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
      llvm.return %0 : !llvm.struct<(i16)>
    }

    // CHECK-LABEL: @gpu_bfloat16_sub
    llvm.func @gpu_bfloat16_sub(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> !llvm.struct<(i16)> {
      // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i16)>
      // CHECK: %[[LOAD0:.*]] = llvm.load %arg0 : !llvm.ptr -> bf16
      // CHECK: %[[LOAD1:.*]] = llvm.load %arg1 : !llvm.ptr -> bf16
      // CHECK: %[[SUB:.*]] = arith.subf %[[LOAD0]], %[[LOAD1]] : bf16
      // CHECK: %[[BC:.*]] = arith.bitcast %[[SUB]] : bf16 to i16
      // CHECK: %[[IN:.*]] = llvm.insertvalue %[[BC]], %[[UNDEF]][0] : !llvm.struct<(i16)> 
      %0 = llvm.call @_ZL27__internal_sm80_device_hsub13__nv_bfloat16S_(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> !llvm.struct<(i16)>
      llvm.return %0 : !llvm.struct<(i16)>
    }

    // CHECK-LABEL: @gpu_bfloat16_neg
    llvm.func @gpu_bfloat16_neg(%arg0: !llvm.ptr) -> !llvm.struct<(i16)> {
      // CHECK: %[[UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(i16)>
      // CHECK: %[[LOAD:.*]] = llvm.load %arg0 : !llvm.ptr -> bf16
      // CHECK: %[[NEG:.*]] = arith.negf %[[LOAD]] : bf16
      // CHECK: %[[BC:.*]] = arith.bitcast %[[NEG]] : bf16 to i16
      // CHECK: %[[IN:.*]] = llvm.insertvalue %[[BC]], %[[UNDEF]][0] : !llvm.struct<(i16)> 
      %0 = llvm.call @_ZL22__internal_device_hneg13__nv_bfloat16(%arg0) : (!llvm.ptr) -> !llvm.struct<(i16)>
      llvm.return %0 : !llvm.struct<(i16)>
    }

  }

  gpu.module @test_module_inline_asm {
    // CHECK-LABEL: @gpu_inline_asm_f32_to_f16
    llvm.func @gpu_inline_asm_f32_to_f16(%arg0: f32) -> i16 {
      // CHECK: %[[TRUNC:.*]] = arith.truncf %arg0 : f32 to f16
      // CHECK: arith.bitcast %[[TRUNC]] : f16 to i16
      %0 = llvm.inline_asm asm_dialect = att "{  cvt.rn.f16.f32 $0, $1;}\n", "=h,f" %arg0 : (f32) -> i16
      llvm.return %0 : i16
    }

    // CHECK-LABEL: @gpu_inline_asm_f16_to_f32
    llvm.func @gpu_inline_asm_f16_to_f32(%arg0: i16) -> f32 {
      // CHECK: %[[CAST:.*]] = arith.bitcast %arg0 : i16 to f16
      // CHECK: arith.extf %[[CAST]] : f16 to f32
      %0 = llvm.inline_asm asm_dialect = att "{  cvt.f32.f16 $0, $1;}\n", "=f,h" %arg0 : (i16) -> f32
      llvm.return %0 : f32
    }
  }

  gpu.module @test_module_rcp {
    llvm.func @__nv_drcp_rn(f64) -> f64
    llvm.func @__nv_frcp_rn(f32) -> f32
    // CHECK-LABEL: @gpu_drcp
    llvm.func @gpu_drcp(%arg0: f64) -> f64 {
      // CHECK: %[[ONE:.*]] = arith.constant 1.000000e+00 : f64
      // CHECK: arith.divf %[[ONE]], %arg0 : f64
      %0 = llvm.call @__nv_drcp_rn(%arg0) : (f64) -> f64
      llvm.return %0 : f64
    }
    // CHECK-LABEL: @gpu_frcp
    llvm.func @gpu_frcp(%arg0: f32) -> f32 {
      // CHECK: %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
      // CHECK: arith.divf %[[ONE]], %arg0 : f32
      %0 = llvm.call @__nv_frcp_rn(%arg0) : (f32) -> f32
      llvm.return %0 : f32
    }
  }
  gpu.module @test_module_fmuladd {
    // CHECK-LABEL: @llvm_fmuladd
    llvm.func @llvm_fmuladd(%arg0: f32, %arg1: f32, %arg2: f32) -> f32 {
      // fmuladd only permits fusing; it must not become the strict math.fma.
      // CHECK: enzymexla.math.fmuladd
      // CHECK-NOT: math.fma
      %0 = "llvm.intr.fmuladd"(%arg0, %arg1, %arg2) : (f32, f32, f32) -> f32
      llvm.return %0 : f32
    }
  }
  gpu.module @test_module_nvvm_rcp {
    // CHECK-LABEL: @gpu_nvvm_rcp
    llvm.func @gpu_nvvm_rcp(%arg0: f32) -> f32 {
      // arith.divf would drop the flushing of subnormals.
      // CHECK: enzymexla.math.rcp_approx_ftz %arg0 : f32
      // CHECK-NOT: arith.divf
      %0 = nvvm.rcp.approx.ftz.f %arg0 : f32
      llvm.return %0 : f32
    }
    // The NVVM dialect has no op for the f64 form.
    // CHECK-LABEL: @gpu_nvvm_rcp_d
    llvm.func @gpu_nvvm_rcp_d(%arg0: f64) -> f64 {
      // CHECK: enzymexla.math.rcp_approx_ftz %arg0 : f64
      %0 = llvm.call_intrinsic "llvm.nvvm.rcp.approx.ftz.d"(%arg0) : (f64) -> f64
      llvm.return %0 : f64
    }
    // CHECK-LABEL: @gpu_nvvm_rcp_f_intrinsic
    llvm.func @gpu_nvvm_rcp_f_intrinsic(%arg0: f32) -> f32 {
      // CHECK: enzymexla.math.rcp_approx_ftz %arg0 : f32
      %0 = llvm.call_intrinsic "llvm.nvvm.rcp.approx.ftz.f"(%arg0) : (f32) -> f32
      llvm.return %0 : f32
    }
  }
  gpu.module @test_module_nvvm_rsqrt_approx {
    // CHECK-LABEL: @gpu_nvvm_rsqrt_approx_f
    llvm.func @gpu_nvvm_rsqrt_approx_f(%arg0: f32) -> f32 {
      // CHECK: math.rsqrt %arg0 fastmath<afn> : f32
      %0 = llvm.call_intrinsic "llvm.nvvm.rsqrt.approx.f"(%arg0) : (f32) -> f32
      llvm.return %0 : f32
    }
    // CHECK-LABEL: @gpu_nvvm_rsqrt_approx_d
    llvm.func @gpu_nvvm_rsqrt_approx_d(%arg0: f64) -> f64 {
      // CHECK: math.rsqrt %arg0 fastmath<afn> : f64
      %0 = llvm.call_intrinsic "llvm.nvvm.rsqrt.approx.d"(%arg0) : (f64) -> f64
      llvm.return %0 : f64
    }
  }
  gpu.module @test_module_erfc {
    llvm.func @__nv_erfcf(f32) -> f32
    llvm.func @__nv_erfc(f64) -> f64
    llvm.func @gpu_erfc(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64)> attributes {llvm.emit_c_interface} {
      // CHECK-COUNT-2: math.erfc
      %0 = llvm.call @__nv_erfcf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_erfc(%arg1) : (f64) -> f64
      %2 = llvm.mlir.undef : !llvm.struct<(f32, f64)>
      %3 = llvm.insertvalue %0, %2[0] : !llvm.struct<(f32, f64)>
      %4 = llvm.insertvalue %1, %3[1] : !llvm.struct<(f32, f64)>
      llvm.return %4 : !llvm.struct<(f32, f64)>
    }
    llvm.func @_mlir_ciface_gpu_erfc(%arg0: !llvm.ptr, %arg1: f32, %arg2: f64) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @gpu_erfc(%arg1, %arg2) : (f32, f64) -> !llvm.struct<(f32, f64)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, f64)>, !llvm.ptr
      llvm.return
    }
  }
  gpu.module @test_module_exp10 {
    llvm.func @__nv_exp10f(f32) -> f32
    llvm.func @__nv_exp10(f64) -> f64
    llvm.func @exp10(f64) -> f64
    // CHECK-LABEL: @gpu_exp10_f32
    llvm.func @gpu_exp10_f32(%arg0: f32) -> f32 {
      // CHECK: %[[LOG2OF10:.*]] = arith.constant {{.*}} : f32
      // CHECK: %[[SCALED:.*]] = arith.mulf %arg0, %[[LOG2OF10]] : f32
      // CHECK: math.exp2 %[[SCALED]] : f32
      %0 = llvm.call @__nv_exp10f(%arg0) : (f32) -> f32
      llvm.return %0 : f32
    }
    // CHECK-LABEL: @gpu_exp10_f64
    llvm.func @gpu_exp10_f64(%arg0: f64) -> f64 {
      // CHECK: %[[LOG2OF10:.*]] = arith.constant {{.*}} : f64
      // CHECK: %[[SCALED:.*]] = arith.mulf %arg0, %[[LOG2OF10]] : f64
      // CHECK: math.exp2 %[[SCALED]] : f64
      %0 = llvm.call @__nv_exp10(%arg0) : (f64) -> f64
      llvm.return %0 : f64
    }
    // CHECK-LABEL: @libm_exp10_f64
    llvm.func @libm_exp10_f64(%arg0: f64) -> f64 {
      // CHECK: %[[LOG2OF10:.*]] = arith.constant {{.*}} : f64
      // CHECK: %[[SCALED:.*]] = arith.mulf %arg0, %[[LOG2OF10]] : f64
      // CHECK: math.exp2 %[[SCALED]] : f64
      %0 = llvm.call @exp10(%arg0) : (f64) -> f64
      llvm.return %0 : f64
    }
  }
  gpu.module @test_module_hypot {
    llvm.func @__nv_hypotf(f32, f32) -> f32
    llvm.func @__nv_hypot(f64, f64) -> f64
    llvm.func @hypotf(f32, f32) -> f32
    llvm.func @hypot(f64, f64) -> f64
    // CHECK-LABEL: llvm.func @gpu_hypot(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32, f64)> {
    // CHECK-NEXT: %0 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32, f64)>
    // CHECK-NEXT: %1 = enzymexla.math.hypot %arg0, %arg0 : (f32, f32) -> f32
    // CHECK-NEXT: %2 = enzymexla.math.hypot %arg1, %arg1 : (f64, f64) -> f64
    // CHECK-NEXT: %3 = enzymexla.math.hypot %arg0, %arg0 : (f32, f32) -> f32
    // CHECK-NEXT: %4 = enzymexla.math.hypot %arg1, %arg1 : (f64, f64) -> f64
    llvm.func @gpu_hypot(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32, f64)> {
      %0 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32, f64)>
      %1 = llvm.call @__nv_hypotf(%arg0, %arg0) : (f32, f32) -> f32
      %2 = llvm.call @__nv_hypot(%arg1, %arg1) : (f64, f64) -> f64
      %3 = llvm.call @hypotf(%arg0, %arg0) : (f32, f32) -> f32
      %4 = llvm.call @hypot(%arg1, %arg1) : (f64, f64) -> f64
      %5 = llvm.insertvalue %1, %0[0] : !llvm.struct<(f32, f64, f32, f64)>
      %6 = llvm.insertvalue %2, %5[1] : !llvm.struct<(f32, f64, f32, f64)>
      %7 = llvm.insertvalue %3, %6[2] : !llvm.struct<(f32, f64, f32, f64)>
      %8 = llvm.insertvalue %4, %7[3] : !llvm.struct<(f32, f64, f32, f64)>
      llvm.return %8 : !llvm.struct<(f32, f64, f32, f64)>
    }
  }
  gpu.module @test_module_nearbyint {
    llvm.func @__nv_nearbyintf(f32) -> f32
    llvm.func @__nv_nearbyint(f64) -> f64
    llvm.func @nearbyintf(f32) -> f32
    llvm.func @nearbyint(f64) -> f64
    // CHECK-LABEL: llvm.func @gpu_nearbyint(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32, f64)> {
    // CHECK-NEXT: %0 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32, f64)>
    // CHECK-NEXT: %1 = math.roundeven %arg0 : f32
    // CHECK-NEXT: %2 = math.roundeven %arg1 : f64
    // CHECK-NEXT: %3 = math.roundeven %arg0 : f32
    // CHECK-NEXT: %4 = math.roundeven %arg1 : f64
    // CHECK-NEXT: %5 = llvm.insertvalue %1, %0[0] : !llvm.struct<(f32, f64, f32, f64)>
    // CHECK-NEXT: %6 = llvm.insertvalue %2, %5[1] : !llvm.struct<(f32, f64, f32, f64)>
    // CHECK-NEXT: %7 = llvm.insertvalue %3, %6[2] : !llvm.struct<(f32, f64, f32, f64)>
    // CHECK-NEXT: %8 = llvm.insertvalue %4, %7[3] : !llvm.struct<(f32, f64, f32, f64)>
    // CHECK-NEXT: llvm.return %8 : !llvm.struct<(f32, f64, f32, f64)>
    // CHECK-NEXT: }
    llvm.func @gpu_nearbyint(%arg0: f32, %arg1: f64) -> !llvm.struct<(f32, f64, f32, f64)> {
      %0 = llvm.call @__nv_nearbyintf(%arg0) : (f32) -> f32
      %1 = llvm.call @__nv_nearbyint(%arg1) : (f64) -> f64
      %2 = llvm.call @nearbyintf(%arg0) : (f32) -> f32
      %3 = llvm.call @nearbyint(%arg1) : (f64) -> f64
      %4 = llvm.mlir.undef : !llvm.struct<(f32, f64, f32, f64)>
      %5 = llvm.insertvalue %0, %4[0] : !llvm.struct<(f32, f64, f32, f64)>
      %6 = llvm.insertvalue %1, %5[1] : !llvm.struct<(f32, f64, f32, f64)>
      %7 = llvm.insertvalue %2, %6[2] : !llvm.struct<(f32, f64, f32, f64)>
      %8 = llvm.insertvalue %3, %7[3] : !llvm.struct<(f32, f64, f32, f64)>
      llvm.return %8 : !llvm.struct<(f32, f64, f32, f64)>
    }
  }
  gpu.module @test_module_llrint {
    llvm.func @__nv_llrintf(f32) -> i64
    llvm.func @__nv_llrint(f64) -> i64
    llvm.func @llrintf(f32) -> i64
    llvm.func @llrint(f64) -> i64
    // CHECK-LABEL: llvm.func @gpu_llrint(%arg0: f32, %arg1: f64) -> !llvm.struct<(i64, i64, i64, i64)> {
    // CHECK-NEXT: %0 = llvm.mlir.undef : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %1 = math.roundeven %arg0 : f32
    // CHECK-NEXT: %2 = arith.fptosi %1 : f32 to i64
    // CHECK-NEXT: %3 = math.roundeven %arg1 : f64
    // CHECK-NEXT: %4 = arith.fptosi %3 : f64 to i64
    // CHECK-NEXT: %5 = math.roundeven %arg0 : f32
    // CHECK-NEXT: %6 = arith.fptosi %5 : f32 to i64
    // CHECK-NEXT: %7 = math.roundeven %arg1 : f64
    // CHECK-NEXT: %8 = arith.fptosi %7 : f64 to i64
    // CHECK-NEXT: %9 = llvm.insertvalue %2, %0[0] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %10 = llvm.insertvalue %4, %9[1] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %11 = llvm.insertvalue %6, %10[2] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %12 = llvm.insertvalue %8, %11[3] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: llvm.return %12 : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: }
    llvm.func @gpu_llrint(%arg0: f32, %arg1: f64) -> !llvm.struct<(i64, i64, i64, i64)> {
      %0 = llvm.call @__nv_llrintf(%arg0) : (f32) -> i64
      %1 = llvm.call @__nv_llrint(%arg1) : (f64) -> i64
      %2 = llvm.call @llrintf(%arg0) : (f32) -> i64
      %3 = llvm.call @llrint(%arg1) : (f64) -> i64
      %4 = llvm.mlir.undef : !llvm.struct<(i64, i64, i64, i64)>
      %5 = llvm.insertvalue %0, %4[0] : !llvm.struct<(i64, i64, i64, i64)>
      %6 = llvm.insertvalue %1, %5[1] : !llvm.struct<(i64, i64, i64, i64)>
      %7 = llvm.insertvalue %2, %6[2] : !llvm.struct<(i64, i64, i64, i64)>
      %8 = llvm.insertvalue %3, %7[3] : !llvm.struct<(i64, i64, i64, i64)>
      llvm.return %8 : !llvm.struct<(i64, i64, i64, i64)>
    }
  }
  gpu.module @test_module_llround {
    llvm.func @__nv_llroundf(f32) -> i64
    llvm.func @__nv_llround(f64) -> i64
    llvm.func @llroundf(f32) -> i64
    llvm.func @llround(f64) -> i64
    // CHECK-LABEL: llvm.func @gpu_llround(%arg0: f32, %arg1: f64) -> !llvm.struct<(i64, i64, i64, i64)> {
    // CHECK-NEXT: %0 = llvm.mlir.undef : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %1 = math.round %arg0 : f32
    // CHECK-NEXT: %2 = arith.fptosi %1 : f32 to i64
    // CHECK-NEXT: %3 = math.round %arg1 : f64
    // CHECK-NEXT: %4 = arith.fptosi %3 : f64 to i64
    // CHECK-NEXT: %5 = math.round %arg0 : f32
    // CHECK-NEXT: %6 = arith.fptosi %5 : f32 to i64
    // CHECK-NEXT: %7 = math.round %arg1 : f64
    // CHECK-NEXT: %8 = arith.fptosi %7 : f64 to i64
    // CHECK-NEXT: %9 = llvm.insertvalue %2, %0[0] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %10 = llvm.insertvalue %4, %9[1] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %11 = llvm.insertvalue %6, %10[2] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: %12 = llvm.insertvalue %8, %11[3] : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: llvm.return %12 : !llvm.struct<(i64, i64, i64, i64)>
    // CHECK-NEXT: }
    llvm.func @gpu_llround(%arg0: f32, %arg1: f64) -> !llvm.struct<(i64, i64, i64, i64)> {
      %0 = llvm.call @__nv_llroundf(%arg0) : (f32) -> i64
      %1 = llvm.call @__nv_llround(%arg1) : (f64) -> i64
      %2 = llvm.call @llroundf(%arg0) : (f32) -> i64
      %3 = llvm.call @llround(%arg1) : (f64) -> i64
      %4 = llvm.mlir.undef : !llvm.struct<(i64, i64, i64, i64)>
      %5 = llvm.insertvalue %0, %4[0] : !llvm.struct<(i64, i64, i64, i64)>
      %6 = llvm.insertvalue %1, %5[1] : !llvm.struct<(i64, i64, i64, i64)>
      %7 = llvm.insertvalue %2, %6[2] : !llvm.struct<(i64, i64, i64, i64)>
      %8 = llvm.insertvalue %3, %7[3] : !llvm.struct<(i64, i64, i64, i64)>
      llvm.return %8 : !llvm.struct<(i64, i64, i64, i64)>
    }
  }
}
