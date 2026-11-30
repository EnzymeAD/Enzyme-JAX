#ifndef ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDGRAPH_H
#define ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDGRAPH_H

#include "src/enzyme_ad/jax/Passes/Distributed/ExportedModules.h"
#include "src/enzyme_ad/jax/Passes/Distributed/ExportedRegions.h"
#include "src/enzyme_ad/jax/Passes/Distributed/HloCollectiveDecoding.h"
#include "src/enzyme_ad/jax/Passes/Distributed/LnsMachine.h"

#include "mlir/IR/Operation.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

// The program the exported-program scorer priced, as a dependency graph of
// its regions and collectives that a simulator trace writer reads (schema
// "enzymexla.exported-graph/1"). It holds the scorer's own cut, prices and
// decoded collectives, so a trace replays exactly what the scorer
// modelled.
//
// Layout
// ------
// One JSON object; each element of its arrays is printed compact on a line
// of its own. Times are nanoseconds and bytes are per device.
//  - mesh: the device count, the launch latency, and per physical axis its
//    extent, id stride, bandwidth and round latency as MeshCostParams reads
//    them, and the most collectives the timeline keeps in flight on its link
//    (Machine::inFlight; null for no limit).
//  - group_sets: each distinct replica-group list once, every group decoded
//    (DecodedGroup), with `whole_axes`: every group is the same product of
//    whole physical axes and together they cover the mesh.
//  - modules: per region module (ExportedModules.h), its id, representative
//    region, region count and price.
//  - nodes, in program order, numbered from 0:
//    - compute: a region, with its module, price and the roofline's flops
//      and bytes. Regions run in order on one stream, so each follows the
//      one before it without an edge.
//    - collective: an HLO collective with its group set, bytes, the
//      planner's price (scorer_ns), its time alone on the timeline
//      (alone_ns; the compute nodes' durations and these sum to serial_ns) and
//      the planner's chain in step order. Each step has its kind, the algorithm
//      its footprint priced it with, the axes and digits its group spans, its
//      group set, its bytes and its times. The chain is that of the op's
//      slowest group when its groups differ (HloCollectiveDecoding.h). A step
//      has its own group set only when the op's groups are one digit set
//      over the whole mesh; otherwise it has the op's, and the op is flagged
//      `irregular` (some group is no product of digits) or `mixed` (its
//      groups have several digit sets or leave devices out).
//    - permute: a collective_permute with its pairs and chain.
//  - edges, held in the nodes: each node's `reads` are the nodes producing
//    its operands.
//    - A region also reads each collective it first receives
//      (RegionCut::firstReceive), which keeps that collective in flight under
//      the regions before it.
//    - A collective or permute is `issued_after` the region the program
//      issues it after (null before the first region).
//    - A collective that moves nothing is no node: whoever reads it reads its
//      operands' producers instead.
//  - scorer: the report's headline, its serial sum and its overlap makespan.
namespace mlir::enzyme::distributed {

// A collective of the scored entry, in program order, with its decoding.
struct GraphCollective {
  Operation *op;
  const DecodedCommunication *decoded;
  // Nanoseconds: its events' times alone on the overlap timeline, its share
  // of the scorer's serial sum.
  double alone;
};

// What the graph is written from: the scorer's state after pricing and its
// rollout.
struct ExportedProgram {
  const RegionCut &cut;
  llvm::ArrayRef<GraphCollective> collectives;
  const RegionModules &modules;
  PhysicalMeshOp mesh;
  // The overlap timeline's machine, which times each chain step alone.
  const lns::Machine &machine;
  llvm::StringRef entry;
  llvm::StringRef backend;
  // Nanoseconds, as the scorer's report gives them.
  double serial;
  double overlap;
};

// Writes `program`'s graph to `path`, or to stdout when it is "-". Emits an
// error at `errorAt` and fails when the file can't be written.
LogicalResult writeExportedGraph(const ExportedProgram &program,
                                 llvm::StringRef path, Operation *errorAt);

} // namespace mlir::enzyme::distributed

#endif // ENZYME_AD_JAX_PASSES_DISTRIBUTED_EXPORTEDGRAPH_H
