// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-lower-fft-to-dot=block-size=0 %s -o /dev/null

// A block size below 1 holds no dense stage.
// expected-error @below {{block-size must be at least 1, got 0}}
module {
}
