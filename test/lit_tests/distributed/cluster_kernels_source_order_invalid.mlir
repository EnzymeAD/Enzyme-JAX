// RUN: enzymexlamlir-opt --verify-diagnostics --cluster-distributed-kernels=kernel-order=depth %s -o /dev/null

// kernel-order takes only waves or source.
// expected-error @below {{unknown kernel-order 'depth' (known: waves, source)}}
module {
}
