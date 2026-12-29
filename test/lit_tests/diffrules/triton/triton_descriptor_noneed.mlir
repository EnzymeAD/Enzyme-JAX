// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=write outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=CONSUME
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=write outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=BORROW
// RUN: sed '/^  tt.descriptor_store %%out/p' %s | enzymexlamlir-opt --enzyme-wrap="infn=write outfn=rev argTys=enzyme_dupnoneed,enzyme_active mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=MULTIPLE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=readback outfn=rev argTys=enzyme_dupnoneed,enzyme_active retTys=enzyme_active mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=READ

// The primal output is dead in each case. A single assignment can also
// borrow its seed when the caller does not require the final shadow.
// CONSUME-LABEL: tt.func private @rev(
// CONSUME-NOT: tt.make_tensor_descriptor %arg0
// CONSUME: %[[SHADOW:.*]] = tt.make_tensor_descriptor %arg1
// CONSUME-NOT: tt.make_tensor_descriptor %arg0
// CONSUME: tt.descriptor_load %[[SHADOW]]
// CONSUME: tt.descriptor_store %[[SHADOW]]
// CONSUME: tt.return
// BORROW-LABEL: tt.func private @rev(
// BORROW-NOT: tt.make_tensor_descriptor %arg0
// BORROW: %[[SHADOW:.*]] = tt.make_tensor_descriptor %arg1
// BORROW-NOT: tt.make_tensor_descriptor %arg0
// BORROW: %[[GRAD:.*]] = tt.descriptor_load %[[SHADOW]]
// BORROW-NOT: tt.descriptor_store
// BORROW: tt.return %[[GRAD]]
// MULTIPLE-LABEL: tt.func private @rev(
// MULTIPLE: %[[SHADOW:.*]] = tt.make_tensor_descriptor %arg1
// MULTIPLE-NOT: tt.make_tensor_descriptor %arg0
// MULTIPLE: tt.descriptor_load %[[SHADOW]]
// MULTIPLE: tt.descriptor_store %[[SHADOW]]
// MULTIPLE: tt.descriptor_load %[[SHADOW]]
tt.func @write(%y: !tt.ptr<f32>, %v: tensor<16x16xf32>) {
  %c0 = arith.constant 0 : i32
  %c16 = arith.constant 16 : i32
  %unit = arith.constant 1 : i64
  %stride = arith.constant 16 : i64
  %out = tt.make_tensor_descriptor %y, [%c16, %c16], [%stride, %unit] : <f32>, <16x16xf32>
  tt.descriptor_store %out[%c0, %c0], %v : !tt.tensordesc<16x16xf32>, tensor<16x16xf32>
  tt.return
}

// READ-LABEL: tt.func private @rev(
// READ: %[[DESC:.*]] = tt.make_tensor_descriptor %arg0
// READ: tt.descriptor_store %[[DESC]]
// READ: tt.descriptor_reduce add
// READ: tt.descriptor_store
tt.func @readback(%y: !tt.ptr<f32>, %v: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c0 = arith.constant 0 : i32
  %c16 = arith.constant 16 : i32
  %unit = arith.constant 1 : i64
  %stride = arith.constant 16 : i64
  %a = tt.make_tensor_descriptor %y, [%c16, %c16], [%stride, %unit] : <f32>, <16x16xf32>
  tt.descriptor_store %a[%c0, %c0], %v : !tt.tensordesc<16x16xf32>, tensor<16x16xf32>
  %b = tt.make_tensor_descriptor %y, [%c16, %c16], [%stride, %unit] : <f32>, <16x16xf32>
  %r = tt.descriptor_load %b[%c0, %c0] : !tt.tensordesc<16x16xf32> -> tensor<16x16xf32>
  tt.return %r : tensor<16x16xf32>
}
