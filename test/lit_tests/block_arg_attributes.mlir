// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s

// Only the arguments of a function's entry block are the function's arguments.
// An argument of any other block must not read the attributes of the function
// argument at the same index, and may have an index no function argument has.

func.func @bounds(%arg0: tensor<4xi8> {enzymexla.bounds = [0 : i8, 10 : i8]}, %cond: i1) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  %zero = stablehlo.constant dense<0> : tensor<4xi8>
  %m1 = stablehlo.constant dense<-1> : tensor<4xi8>
  %m2 = stablehlo.constant dense<-2> : tensor<4xi8>
  %m3 = stablehlo.constant dense<-3> : tensor<4xi8>
  cf.cond_br %cond, ^bb1(%arg0, %arg0, %arg0 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>),
                    ^bb1(%m1, %m2, %m3 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>)
^bb1(%x: tensor<4xi8>, %y: tensor<4xi8>, %z: tensor<4xi8>):
  %cx = stablehlo.compare GE, %x, %zero, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  %cy = stablehlo.compare GE, %y, %zero, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  %cz = stablehlo.compare GE, %z, %zero, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  return %cx, %cy, %cz : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}
// CHECK-LABEL: func.func @bounds
// CHECK:       ^bb1(%[[X:.+]]: tensor<4xi8>, %[[Y:.+]]: tensor<4xi8>, %[[Z:.+]]: tensor<4xi8>):
// CHECK:         %[[CX:.+]] = stablehlo.compare GE, %[[X]], %{{.+}}, SIGNED
// CHECK:         %[[CY:.+]] = stablehlo.compare GE, %[[Y]], %{{.+}}, SIGNED
// CHECK:         %[[CZ:.+]] = stablehlo.compare GE, %[[Z]], %{{.+}}, SIGNED
// CHECK:         return %[[CX]], %[[CY]], %[[CZ]]

func.func @guaranteed(%arg0: tensor<4xi64> {enzymexla.non_negative = #enzymexla.guaranteed<GUARANTEED>}, %cond: i1) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  %zero = stablehlo.constant dense<0> : tensor<4xi64>
  %m1 = stablehlo.constant dense<-1> : tensor<4xi64>
  %m2 = stablehlo.constant dense<-2> : tensor<4xi64>
  %m3 = stablehlo.constant dense<-3> : tensor<4xi64>
  cf.cond_br %cond, ^bb1(%arg0, %arg0, %arg0 : tensor<4xi64>, tensor<4xi64>, tensor<4xi64>),
                    ^bb1(%m1, %m2, %m3 : tensor<4xi64>, tensor<4xi64>, tensor<4xi64>)
^bb1(%x: tensor<4xi64>, %y: tensor<4xi64>, %z: tensor<4xi64>):
  %cx = stablehlo.compare LT, %x, %zero, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %cy = stablehlo.compare LT, %y, %zero, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %cz = stablehlo.compare LT, %z, %zero, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  return %cx, %cy, %cz : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}
// CHECK-LABEL: func.func @guaranteed
// CHECK:       ^bb1(%[[X:.+]]: tensor<4xi64>, %[[Y:.+]]: tensor<4xi64>, %[[Z:.+]]: tensor<4xi64>):
// CHECK:         %[[CX:.+]] = stablehlo.compare LT, %[[X]], %{{.+}}, SIGNED
// CHECK:         %[[CY:.+]] = stablehlo.compare LT, %[[Y]], %{{.+}}, SIGNED
// CHECK:         %[[CZ:.+]] = stablehlo.compare LT, %[[Z]], %{{.+}}, SIGNED
// CHECK:         return %[[CX]], %[[CY]], %[[CZ]]
