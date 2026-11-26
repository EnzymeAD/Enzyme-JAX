// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=lower" --verify-diagnostics %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="prune=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-PRUNE %s

// A stage the pass doesn't print is an option error, reported before any unit
// is read.

// expected-error @+1 {{unknown `stage` 'lower': expected `family`, `pool`, `degrees`, `alphabet`, `price` or `frontier`}}
module {
}

// A prune mode other than on, off and check is an option error too.
// UNKNOWN-PRUNE: error: unknown `prune` 'sometimes': expected `on`, `off` or `check`
