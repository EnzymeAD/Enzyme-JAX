// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=price level=3" --verify-diagnostics %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="stage=price order=sideways" %s 2>&1 | FileCheck --check-prefix=ORDER %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="stage=price tile-doublings=two" %s 2>&1 | FileCheck --check-prefix=DOUBLINGS %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="stage=price tile-doublings=63" %s 2>&1 | FileCheck --check-prefix=ABOVE %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="stage=price tile-doublings=-63" %s 2>&1 | FileCheck --check-prefix=BELOW %s

// `stage=price` options out of range are option errors, reported before any
// unit is read.

// ORDER: unknown `order` 'sideways': expected `forward` or `reverse`
// DOUBLINGS: `tile-doublings` 'two' is not an integer
// ABOVE: `tile-doublings` 63 is outside -62 to 62
// BELOW: `tile-doublings` -63 is outside -62 to 62

// expected-error @+1 {{unknown `level` 3: expected 0, 1 or 2}}
module {
}
