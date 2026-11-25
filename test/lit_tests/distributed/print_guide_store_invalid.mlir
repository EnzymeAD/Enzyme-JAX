// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=lower" --verify-diagnostics %s

// A stage the pass doesn't print is an option error, reported before any unit
// is read.

// expected-error @+1 {{unknown `stage` 'lower': expected `family`, `pool`, `degrees`, `alphabet`, `price` or `frontier`}}
module {
}
