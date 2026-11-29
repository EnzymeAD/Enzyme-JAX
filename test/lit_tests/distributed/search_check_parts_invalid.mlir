// check-parts takes a count or 'all', under either search.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=mcts check-parts=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOGUS
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns check-parts=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOGUS
// BOGUS: error: distributed-search-strategies: check-parts must be empty, 'all' or a count, got 'bogus'

// check-parts is an error under unit-plans=guide, whose units price from mask frontiers.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=guide check-parts=all" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUIDE
// GUIDE: error: distributed-search-strategies: check-parts can't check unit-plans=guide

// check-parts is an error under unit-plans=sparse.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=sparse check-parts=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE
// SPARSE: error: distributed-search-strategies: not yet implemented: check-parts under unit-plans=sparse

// An empty value asks for no check; this module has no main function, which the search reports.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=guide check-parts= search-rollouts=2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY
// EMPTY-NOT: check-parts
// EMPTY: error: the prepared program needs a function @main

module {
  %0 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %1 = axis.factor %0 : !distributed.logical_mesh_axis<8> <8, 1>
  %2 = axis.product (%1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
