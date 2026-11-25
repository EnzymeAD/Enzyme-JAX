// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=frontier frontier-samples=4" --verify-diagnostics %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="stage=frontier order=sideways" %s 2>&1 | FileCheck --check-prefix=ORDER %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="stage=frontier tile-doublings=two" %s 2>&1 | FileCheck --check-prefix=DOUBLINGS %s

// `stage=frontier` options out of range are option errors, reported before
// any unit is read.

// ORDER: unknown `order` 'sideways': expected `forward` or `reverse`
// DOUBLINGS: `tile-doublings` 'two' is not an integer

// expected-error @+1 {{`frontier-samples` 4 is above 3}}
module {
}
