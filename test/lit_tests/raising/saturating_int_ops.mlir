// RUN: enzymexlamlir-opt --libdevice-funcs-raise --split-input-file %s | FileCheck %s --check-prefix=RAISE
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(libdevice-funcs-raise,raise-affine-to-stablehlo,arith-raise{stablehlo=true})" --split-input-file %s | FileCheck %s --check-prefix=HLO

// Unsigned saturating subtraction raises to unsigned compare + select so
// values with the high bit set compare as unsigned after arith-raise.
module {
  func.func @usub_sat_i32(%a: memref<8xi32>, %b: memref<8xi32>, %out: memref<8xi32>) {
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %a[%i] : memref<8xi32>
      %y = affine.load %b[%i] : memref<8xi32>
      %z = llvm.intr.usub.sat(%x, %y) : (i32, i32) -> i32
      affine.store %z, %out[%i] : memref<8xi32>
    }
    return
  }
}

// RAISE-LABEL: func.func @usub_sat_i32
// RAISE-NOT:   llvm.intr.usub.sat
// RAISE:       %[[ZERO:.+]] = arith.constant 0 : i32
// RAISE:       %[[GT:.+]] = arith.cmpi ugt, %[[X:.+]], %[[Y:.+]] : i32
// RAISE:       %[[DIFF:.+]] = arith.subi %[[X]], %[[Y]] : i32
// RAISE:       arith.select %[[GT]], %[[DIFF]], %[[ZERO]] : i32

// HLO-LABEL:   func.func private @usub_sat_i32_raised
// HLO-NOT:     llvm.intr.usub.sat
// HLO:         stablehlo.compare GT, {{.*}}, UNSIGNED
// HLO:         stablehlo.subtract
// HLO:         stablehlo.select

// -----

module {
  func.func @uadd_sat_i32(%a: memref<8xi32>, %b: memref<8xi32>, %out: memref<8xi32>) {
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %a[%i] : memref<8xi32>
      %y = affine.load %b[%i] : memref<8xi32>
      %z = llvm.intr.uadd.sat(%x, %y) : (i32, i32) -> i32
      affine.store %z, %out[%i] : memref<8xi32>
    }
    return
  }
}

// RAISE-LABEL: func.func @uadd_sat_i32
// RAISE-NOT:   llvm.intr.uadd.sat
// RAISE:       %[[MAX:.+]] = arith.constant -1 : i32
// RAISE:       %[[SUM:.+]] = arith.addi %[[X:.+]], %[[Y:.+]] : i32
// RAISE:       %[[OV:.+]] = arith.cmpi ult, %[[SUM]], %[[X]] : i32
// RAISE:       arith.select %[[OV]], %[[MAX]], %[[SUM]] : i32

// HLO-LABEL:   func.func private @uadd_sat_i32_raised
// HLO-NOT:     llvm.intr.uadd.sat
// HLO:         stablehlo.add
// HLO:         stablehlo.compare LT, {{.*}}, UNSIGNED
// HLO:         stablehlo.select

// -----

module {
  func.func @sadd_sat_i32(%a: memref<8xi32>, %b: memref<8xi32>, %out: memref<8xi32>) {
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %a[%i] : memref<8xi32>
      %y = affine.load %b[%i] : memref<8xi32>
      %z = llvm.intr.sadd.sat(%x, %y) : (i32, i32) -> i32
      affine.store %z, %out[%i] : memref<8xi32>
    }
    return
  }
}

// RAISE-LABEL: func.func @sadd_sat_i32
// RAISE-NOT:   llvm.intr.sadd.sat
// RAISE-DAG:   %[[ZERO:.+]] = arith.constant 0 : i32
// RAISE-DAG:   %[[MIN:.+]] = arith.constant -2147483648 : i32
// RAISE-DAG:   %[[MAX:.+]] = arith.constant 2147483647 : i32
// RAISE:       %[[SUM:.+]] = arith.addi %[[X:.+]], %[[Y:.+]] : i32
// RAISE:       %[[XA:.+]] = arith.xori %[[SUM]], %[[X]] : i32
// RAISE:       %[[XB:.+]] = arith.xori %[[SUM]], %[[Y]] : i32
// RAISE:       %[[SC:.+]] = arith.andi %[[XA]], %[[XB]] : i32
// RAISE:       %[[OV:.+]] = arith.cmpi slt, %[[SC]], %[[ZERO]] : i32
// RAISE:       %[[NEG:.+]] = arith.cmpi slt, %[[X]], %[[ZERO]] : i32
// RAISE:       %[[SAT:.+]] = arith.select %[[NEG]], %[[MIN]], %[[MAX]] : i32
// RAISE:       arith.select %[[OV]], %[[SAT]], %[[SUM]] : i32

// HLO-LABEL:   func.func private @sadd_sat_i32_raised
// HLO-NOT:     llvm.intr.sadd.sat
// HLO:         stablehlo.add
// HLO:         stablehlo.xor
// HLO:         stablehlo.xor
// HLO:         stablehlo.and
// HLO:         stablehlo.compare LT, {{.*}}, SIGNED
// HLO:         stablehlo.compare LT, {{.*}}, SIGNED
// HLO:         stablehlo.select
// HLO:         stablehlo.select

// -----

module {
  func.func @ssub_sat_i32(%a: memref<8xi32>, %b: memref<8xi32>, %out: memref<8xi32>) {
    affine.parallel (%i) = (0) to (8) {
      %x = affine.load %a[%i] : memref<8xi32>
      %y = affine.load %b[%i] : memref<8xi32>
      %z = llvm.intr.ssub.sat(%x, %y) : (i32, i32) -> i32
      affine.store %z, %out[%i] : memref<8xi32>
    }
    return
  }
}

// RAISE-LABEL: func.func @ssub_sat_i32
// RAISE-NOT:   llvm.intr.ssub.sat
// RAISE-DAG:   %[[ZERO:.+]] = arith.constant 0 : i32
// RAISE-DAG:   %[[MIN:.+]] = arith.constant -2147483648 : i32
// RAISE-DAG:   %[[MAX:.+]] = arith.constant 2147483647 : i32
// RAISE:       %[[DIFF:.+]] = arith.subi %[[X:.+]], %[[Y:.+]] : i32
// RAISE:       %[[AB:.+]] = arith.xori %[[X]], %[[Y]] : i32
// RAISE:       %[[RA:.+]] = arith.xori %[[DIFF]], %[[X]] : i32
// RAISE:       %[[SC:.+]] = arith.andi %[[AB]], %[[RA]] : i32
// RAISE:       %[[OV:.+]] = arith.cmpi slt, %[[SC]], %[[ZERO]] : i32
// RAISE:       %[[NEG:.+]] = arith.cmpi slt, %[[X]], %[[ZERO]] : i32
// RAISE:       %[[SAT:.+]] = arith.select %[[NEG]], %[[MIN]], %[[MAX]] : i32
// RAISE:       arith.select %[[OV]], %[[SAT]], %[[DIFF]] : i32

// HLO-LABEL:   func.func private @ssub_sat_i32_raised
// HLO-NOT:     llvm.intr.ssub.sat
// HLO:         stablehlo.subtract
// HLO:         stablehlo.xor
// HLO:         stablehlo.xor
// HLO:         stablehlo.and
// HLO:         stablehlo.compare LT, {{.*}}, SIGNED
// HLO:         stablehlo.compare LT, {{.*}}, SIGNED
// HLO:         stablehlo.select
// HLO:         stablehlo.select

// -----

// Non-32-bit widths (i8, i64) generate width-accurate APInt bounds.
module {
  func.func @sat_i8_i64(%a8: memref<4xi8>, %b8: memref<4xi8>, %o8: memref<4xi8>,
                        %a64: memref<4xi64>, %b64: memref<4xi64>, %o64: memref<4xi64>) {
    affine.parallel (%i) = (0) to (4) {
      %x8 = affine.load %a8[%i] : memref<4xi8>
      %y8 = affine.load %b8[%i] : memref<4xi8>
      %r8 = llvm.intr.sadd.sat(%x8, %y8) : (i8, i8) -> i8
      affine.store %r8, %o8[%i] : memref<4xi8>

      %x64 = affine.load %a64[%i] : memref<4xi64>
      %y64 = affine.load %b64[%i] : memref<4xi64>
      %r64 = llvm.intr.ssub.sat(%x64, %y64) : (i64, i64) -> i64
      affine.store %r64, %o64[%i] : memref<4xi64>
    }
    return
  }
}

// RAISE-LABEL: func.func @sat_i8_i64
// RAISE-NOT:   llvm.intr.
// RAISE-DAG:   arith.constant -128 : i8
// RAISE-DAG:   arith.constant 127 : i8
// RAISE-DAG:   arith.constant -9223372036854775808 : i64
// RAISE-DAG:   arith.constant 9223372036854775807 : i64

// HLO-LABEL:   func.func private @sat_i8_i64_raised
// HLO-NOT:     llvm.intr.
// HLO:         stablehlo.add {{.*}} : tensor<4xi8>
// HLO:         stablehlo.subtract {{.*}} : tensor<4xi64>

// -----

// 1-bit saturating operations avoid arith.addi/subi on i1 (which arith-raise
// lowers as boolean arithmetic rather than mod-2).
module {
  func.func @sat_i1(%a: memref<4xi1>, %b: memref<4xi1>, %o1: memref<4xi1>, %o2: memref<4xi1>, %o3: memref<4xi1>, %o4: memref<4xi1>) {
    affine.parallel (%i) = (0) to (4) {
      %x = affine.load %a[%i] : memref<4xi1>
      %y = affine.load %b[%i] : memref<4xi1>
      %r1 = llvm.intr.usub.sat(%x, %y) : (i1, i1) -> i1
      %r2 = llvm.intr.uadd.sat(%x, %y) : (i1, i1) -> i1
      %r3 = llvm.intr.ssub.sat(%x, %y) : (i1, i1) -> i1
      %r4 = llvm.intr.sadd.sat(%x, %y) : (i1, i1) -> i1
      affine.store %r1, %o1[%i] : memref<4xi1>
      affine.store %r2, %o2[%i] : memref<4xi1>
      affine.store %r3, %o3[%i] : memref<4xi1>
      affine.store %r4, %o4[%i] : memref<4xi1>
    }
    return
  }
}

// RAISE-LABEL: func.func @sat_i1
// RAISE-NOT:   llvm.intr.
// RAISE-NOT:   arith.addi
// RAISE-NOT:   arith.subi
// RAISE:       %[[TRUE:.+]] = arith.constant true
// RAISE:       %[[X:.+]] = affine.load %arg0
// RAISE:       %[[Y:.+]] = affine.load %arg1
// RAISE:       %[[NOTY1:.+]] = arith.xori %[[Y]], %[[TRUE]] : i1
// RAISE:       %[[R1:.+]] = arith.andi %[[X]], %[[NOTY1]] : i1
// RAISE:       %[[R2:.+]] = arith.ori %[[X]], %[[Y]] : i1
// RAISE:       %[[NOTY2:.+]] = arith.xori %[[Y]], %[[TRUE]] : i1
// RAISE:       %[[R3:.+]] = arith.andi %[[X]], %[[NOTY2]] : i1
// RAISE:       %[[R4:.+]] = arith.ori %[[X]], %[[Y]] : i1

// HLO-LABEL:   func.func private @sat_i1_raised
// HLO-NOT:     llvm.intr.
// HLO:         stablehlo.xor
// HLO:         stablehlo.and
// HLO:         stablehlo.or

// -----

// Vector forms are left untouched, matching the scalar-only patterns in
// libdevice-funcs-raise.
module {
  func.func @usub_sat_vec(%a: vector<4xi32>, %b: vector<4xi32>) -> vector<4xi32> {
    %z = llvm.intr.usub.sat(%a, %b) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
    return %z : vector<4xi32>
  }
}

// RAISE-LABEL: func.func @usub_sat_vec
// RAISE:       llvm.intr.usub.sat(%arg0, %arg1) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
// HLO-LABEL:   func.func @usub_sat_vec
// HLO:         llvm.intr.usub.sat(%arg0, %arg1) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
