#ifndef ENZYME_AD_JAX_REACTANT_EXTRA_BATCH_PARTITIONER_H_
#define ENZYME_AD_JAX_REACTANT_EXTRA_BATCH_PARTITIONER_H_

namespace reactant {
namespace reactant_ffi {

// Registers SPMD batch CustomCallPartitioners for EnzymeXLA JIT custom calls
// (`enzymexla_compile_cpu`, `enzymexla_compile_gpu`, and their `_with_error`
// variants) as well as batched GPU LAPACK/cuSOLVER/hipSOLVER custom calls.
void registerBatchCustomCallPartitioners();

}  // namespace reactant_ffi
}  // namespace reactant

#endif  // ENZYME_AD_JAX_REACTANT_EXTRA_BATCH_PARTITIONER_H_
