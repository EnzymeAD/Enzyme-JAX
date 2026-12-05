#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDDEVICECLASSES_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDDEVICECLASSES_H

#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <vector>

// The device classes of an exported program that branches on the device: a
// merged pipeline program (as Alpa's pipeshard output is merged) runs each
// submesh's stage in a stablehlo.case whose index is a constant table read at
// partition_id. Such a program is priced per class of devices taking the same
// branches, each class's program the entry with its branches inlined.
//
// A case is resolved when its index is a function of partition_id and
// constants alone that branchIndexOnDevice can evaluate: partition_id,
// constants, convert, reshape, slice and dynamic_slice, the table lookup a
// merged program emits. Other cases stay in the program, which the scorer
// then rejects (diagnoseUnpriceable).
namespace mlir::enzyme::distributed {

// The branch `caseOp` takes on `device`, or none when its index is not a
// function of partition_id the evaluator reads. An index out of range takes
// the last branch, as StableHLO's case does.
std::optional<unsigned> branchIndexOnDevice(stablehlo::CaseOp caseOp,
                                            int64_t device);

// Whether `caseOp` takes a known branch on every one of `devices` devices.
bool isResolvedPerDevice(stablehlo::CaseOp caseOp, unsigned devices);

// The devices that take the same branch in every resolved case, and their
// program.
struct DeviceClass {
  // Rising; classes are ordered by their first device.
  llvm::SmallVector<int64_t> devices;
  // The module holding `entry`: a clone of the prepared module with each
  // resolved case replaced by the class's branch, or, when the program has no
  // resolved case, the prepared module itself (not owned).
  OwningOpRef<ModuleOp> owned;
  func::FuncOp entry;
  // Per collective of `entry`, its position among the collectives of the
  // prepared entry in walk order. The same position in two classes' entries
  // is the same collective, issued by both.
  llvm::DenseMap<Operation *, unsigned> collectiveIds;
};

// Splits the `devices` devices of `entry`, a prepared entry in `module`, into
// their classes. A program without resolved cases is one class of every
// device, its entry `entry` itself.
std::vector<DeviceClass> splitDeviceClasses(ModuleOp module, func::FuncOp entry,
                                            unsigned devices);

// Whether a device of `devices` takes part in `collective`, decoded as
// `decoded`: is the source or target of a permute pair between two devices,
// or a member of a group of more than one device. On any other device it
// moves nothing.
bool takesPart(Operation *collective, const DecodedCommunication &decoded,
               llvm::ArrayRef<int64_t> devices);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDDEVICECLASSES_H
