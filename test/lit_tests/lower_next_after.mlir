// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm='backend=cuda' | FileCheck %s
// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm='backend=cpu' | FileCheck %s

func.func @next_after(%x: f32, %y: f32) -> f32 {
  %r = enzymexla.math.next_after %x, %y : f32
  return %r : f32
}

// CHECK-LABEL: llvm.func @next_after(%arg0: f32, %arg1: f32) -> f32
// CHECK-DAG:     %[[SIGN:.+]] = llvm.mlir.constant(-2147483648 : i32) : i32
// CHECK-DAG:     %[[MINUS_ONE:.+]] = llvm.mlir.constant(-1 : i32) : i32
// CHECK-DAG:     %[[ZERO:.+]] = llvm.mlir.constant(0.000000e+00 : f32) : f32
// CHECK-DAG:     %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG:     %[[X:.+]] = llvm.bitcast %arg0 : f32 to i32
// CHECK-DAG:     %[[Y:.+]] = llvm.bitcast %arg1 : f32 to i32
// CHECK-DAG:     %[[POS:.+]] = llvm.fcmp "ogt" %arg0, %[[ZERO]] : f32
// CHECK-DAG:     %[[UP:.+]] = llvm.fcmp "olt" %arg0, %arg1 : f32
// CHECK:         %[[AWAY:.+]] = llvm.icmp "eq" %[[UP]], %[[POS]] : i1
// CHECK:         %[[STEP:.+]] = llvm.select %[[AWAY]], %[[ONE]], %[[MINUS_ONE]] : i1, i32
// CHECK:         %[[STEPPED:.+]] = llvm.add %[[X]], %[[STEP]] : i32
// CHECK:         %[[YSIGN:.+]] = llvm.and %[[Y]], %[[SIGN]] : i32
// CHECK:         %[[TINY:.+]] = llvm.or %[[YSIGN]], %[[ONE]] : i32
// CHECK:         %[[IS_ZERO:.+]] = llvm.fcmp "oeq" %arg0, %[[ZERO]] : f32
// CHECK:         %[[BITS:.+]] = llvm.select %[[IS_ZERO]], %[[TINY]], %[[STEPPED]] : i1, i32
// CHECK:         %[[NEXT:.+]] = llvm.bitcast %[[BITS]] : i32 to f32
// CHECK:         %[[EQ:.+]] = llvm.fcmp "oeq" %arg0, %arg1 : f32
// CHECK:         %[[RES:.+]] = llvm.select %[[EQ]], %arg1, %[[NEXT]] : i1, f32
// CHECK:         %[[NAN:.+]] = llvm.fadd %arg0, %arg1 : f32
// CHECK:         %[[UNO:.+]] = llvm.fcmp "uno" %arg0, %arg1 : f32
// CHECK:         %[[OUT:.+]] = llvm.select %[[UNO]], %[[NAN]], %[[RES]] : i1, f32
// CHECK:         llvm.return %[[OUT]] : f32
