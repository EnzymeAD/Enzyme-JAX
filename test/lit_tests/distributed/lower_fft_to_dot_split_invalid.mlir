// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-lower-fft-to-dot=split=radix2 %s -o /dev/null

// split takes only largest-first or balanced.
// expected-error @below {{unknown split 'radix2' (known: largest-first, balanced)}}
module {
}
