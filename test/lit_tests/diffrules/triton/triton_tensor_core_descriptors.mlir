// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=projections gradient-args=0,1 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=projections gradient-args=0,1 gradient-grid=2,1,1" | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=projections tensor-core-reduce=true" | FileCheck %s --check-prefix=OFF
// RUN: sed 's/tt.descriptor_reduce add/tt.descriptor_reduce min/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=projections gradient-args=0,1 gradient-grid=2,1,1 tensor-core-reduce=true" | FileCheck %s --check-prefix=OFF

// A shared weight update transposes one dot. The activation gradient
// combines two products in registers before a single TMA update.
// CHECK-LABEL: tt.func @projections(
// CHECK: %[[W:.*]] = tt.dot %arg2, {{.*}} : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
// CHECK-NOT: arith.truncf %[[W]]
// CHECK: %[[WT:.*]] = tt.trans %[[W]]
// CHECK: tt.descriptor_reduce add, {{.*}}, %[[WT]] : !tt.tensordesc<16x16xf32>
// CHECK: %[[A:.*]] = tt.dot {{.*}} : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
// CHECK: %[[B:.*]] = tt.dot {{.*}} : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
// CHECK: %[[SUM:.*]] = arith.addf %[[A]], %[[B]] fastmath<fast> : tensor<16x16xf32>
// CHECK: %[[H:.*]] = arith.truncf %[[SUM]]
// CHECK: tt.descriptor_reduce add, {{.*}}, %[[H]] : !tt.tensordesc<16x16xbf16>
// OFF-LABEL: tt.func @projections(
// OFF-COUNT-3: tt.dot {{.*}} : tensor<16x16xf32> * tensor<16x16xf32>
// OFF: arith.addf {{.*}} : tensor<16x16xbf16>
tt.func @projections(%w: !tt.ptr<f32>, %h: !tt.ptr<bf16>, %x: tensor<16x16xbf16>, %g: tensor<16x16xbf16>, %dy: tensor<16x16xf32>) {
  %c0 = arith.constant 0 : i32
  %c16 = arith.constant 16 : i32
  %unit = arith.constant 1 : i64
  %stride = arith.constant 16 : i64
  %dw = tt.make_tensor_descriptor %w, [%c16, %c16], [%stride, %unit] : <f32>, <16x16xf32>
  %dh = tt.make_tensor_descriptor %h, [%c16, %c16], [%stride, %unit] : <bf16>, <16x16xbf16>
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %a = arith.extf %x : tensor<16x16xbf16> to tensor<16x16xf32>
  %b = arith.extf %g : tensor<16x16xbf16> to tensor<16x16xf32>
  %p = tt.dot %a, %dy, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %l = arith.truncf %p : tensor<16x16xf32> to tensor<16x16xbf16>
  %t = tt.trans %l {order = array<i32: 1, 0>} : tensor<16x16xbf16> -> tensor<16x16xbf16>
  %r = arith.extf %t : tensor<16x16xbf16> to tensor<16x16xf32>
  tt.descriptor_reduce add, %dw[%c0, %c0], %r : !tt.tensordesc<16x16xf32>, tensor<16x16xf32>
  %q = tt.dot %dy, %a, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %s = tt.dot %dy, %b, %zero : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  %y = arith.truncf %q : tensor<16x16xf32> to tensor<16x16xbf16>
  %z = arith.truncf %s : tensor<16x16xf32> to tensor<16x16xbf16>
  %sum = arith.addf %y, %z fastmath<fast> : tensor<16x16xbf16>
  tt.descriptor_reduce add, %dh[%c0, %c0], %sum : !tt.tensordesc<16x16xbf16>, tensor<16x16xbf16>
  tt.return
}
