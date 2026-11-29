// RUN: enzymexlamlir-opt --verify-diagnostics "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=lowering,bogus" %s -o /dev/null
// RUN: not enzymexlamlir-opt --distributed-per-device-lowering=mutate-lowered-units=lowering %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WITHOUT

// mutate-lowered-units lists only the mutations the check knows.
// expected-error@below {{mutate-lowered-units lists `lowering`, `assignment`, `reads`, `pieces`, `outputs`, `kind`, `collective`, `communication`, `communication-ids`, `communication-channel`, `run`, `glued`, `outside`, `skip`, `chunk-assignment`, `chunk-count`, `chunk-swap`, `chunk-partition` and `chunk-late-edge`, not `bogus`}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// mutate-lowered-units breaks the check's comparisons, so it fails without
// check-lowered-units rather than doing nothing.
// WITHOUT: error: distributed-per-device-lowering: mutate-lowered-units goes only with check-lowered-units
