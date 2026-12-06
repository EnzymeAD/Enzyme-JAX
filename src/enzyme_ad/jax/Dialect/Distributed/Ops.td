#ifndef ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPS_TD
#define ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPS_TD

include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "stablehlo/dialect/Base.td"
include "shardy/dialect/sdy/ir/attrs.td"
include "shardy/dialect/sdy/ir/op_interface.td"

include "Dialect.td"
include "Types.td"
include "Interfaces.td"
include "Attributes.td"
include "src/enzyme_ad/jax/Dialect/Axis/Dialect.td"
include "src/enzyme_ad/jax/Dialect/Axis/Types.td"

// Marker for distributed metadata ops that are semantically pure.
def PureDistributedMetadata : TraitList<[PureMetadataTrait]>;
// Marker for distributed metadata declarations that must be effectful.
def DeclarativeDistributedMetadata : TraitList<[DeclarativeMetadataTrait]>;

def PhysicalMeshOp
  : DistributedOp<"PhysicalMesh", [DeclarativeDistributedMetadata, Symbol,
                                    SymbolName, SymbolVisibility]> {
  let description = [{Declares a mesh of device targets along with their local
                          communication hierarchy.

    Optional performance metadata for cost models. All values are F64 in SI
    units and every attribute may be omitted; a consumer substitutes the
    defaults of MeshCostMetadata.h (an H100 class device on a 50 GB/s port).
      - axis_bandwidths: bytes/s of one device's port on each axis, one
        direction, one per entry of axes. The port is all of the device's
        outgoing links on the axis: both neighbours' on a ring.
      - axis_latencies: seconds per communication round on each axis, one
        per entry of axes. On a ring or line axis a round is one hop.
      - axis_topologies: how the devices of each axis are connected, one per
        entry of axes. `switch`: every pair of devices is one hop apart.
        `ring`: each device links to its two neighbours in axis order, the
        last to the first. `line`: as a ring without the link between the
        last and the first. Absent means every axis is `switch`.
      - collective_groups: present when the runtime runs only collective
        groups whose chips one cycle of direct links visits, as Trainium2's
        NeuronLink torus does (CollectiveGroupRule, CollectiveCost.h); a
        chip is a device's coordinates on the `ring` and `line` axes. The
        collective decomposer then carries any other group over the ring
        that encloses it. Optional boolean keys, each true when absent:
        `linked_pairs` (two linked chips form a group), `wraparound_pairs`
        (a ring's wraparound link joins a pair), `multi_axis_groups` (a
        group may span several ring or line axes) and `linked_permutes`
        (a permute's pairs must join linked chips). Absent, every group
        runs.
      - launch_latency: seconds of fixed cost to launch any collective.
      - axis_collectives_in_flight: on each axis, the most collectives the
        backend keeps in flight on one device's port, one per entry of axes;
        0 sets no limit. Without it, every axis keeps two in flight.
      - device_flops: peak FLOP/s of one device.
      - device_mem_bandwidth: peak local memory bytes/s of one device.
      - device_memory_capacity: bytes one device holds, an I64 above 0. The
        plan search ranks plans that exceed it after those that fit.
      - overlap: how the backend overlaps a collective with the work beside
        it. `none`: it doesn't, and the plan search proposes no chunk runs.
        `emit`: it overlaps what the program emits as chunks, so the search
        prices and writes chunk runs. `backend`: it streams by itself, so the
        search prices runs as its model of that streaming and writes none.
        Absent means `emit`.
      - cost_backend_args: arguments for the cost backend device_target
        names, which checks them (CostBackend::checkArguments); each backend
        documents its keys. The in-house backend's `flops` and
        `memory_bandwidth` set the rates of its kernel prices in place of
        device_flops and device_mem_bandwidth, which the search's machine
        model and other per-op estimates outside the backend keep reading.
      - cost_backend_optimistic: arguments for the in-house optimistic
        estimate when another backend is named, carried for that backend's
        ladder of prices; no code reads it.
  }];
  let arguments = (ins SymbolNameAttr : $sym_name, StrAttr : $device_target,
                     ArrayAttr : $axes, // array of physical axis types.
                     OptionalAttr<F64ArrayAttr> : $axis_bandwidths,
                     OptionalAttr<F64ArrayAttr> : $axis_latencies,
                     OptionalAttr<StrArrayAttr> : $axis_topologies,
                     OptionalAttr<DictionaryAttr> : $collective_groups,
                     OptionalAttr<F64Attr> : $launch_latency,
                     OptionalAttr<I64ArrayAttr> : $axis_collectives_in_flight,
                     OptionalAttr<F64Attr> : $device_flops,
                     OptionalAttr<F64Attr> : $device_mem_bandwidth,
                     OptionalAttr<I64Attr> : $device_memory_capacity,
                     OptionalAttr<StrAttr> : $overlap,
                     OptionalAttr<DictionaryAttr> : $cost_backend_args,
                     OptionalAttr<DictionaryAttr> : $cost_backend_optimistic,
                     OptionalAttr<StrAttr> : $sym_visibility
  );
  let assemblyFormat =
      "$sym_name `device_target` $device_target `axes` $axes attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    // Product of every physical axis's extent -- the total number of
    // devices this mesh spans.
    uint64_t getDeviceCount();
  }];
}

def GetPhysicalMeshAxesOp
    : DistributedOp<"GetPhysicalMeshAxes", [
  PureDistributedMetadata, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let description =
      [{Resolves a module -
        level physical mesh symbol into one SSA axis value per mesh axis.}];
  let arguments = (ins FlatSymbolRefAttr : $physical_mesh);
  let results = (outs Variadic<PhysicalCommAxisType> : $axes);
  let assemblyFormat = "$physical_mesh attr-dict `:` type($axes)";
}

def LogicalMeshAxesOp : DistributedOp<"LogicalMeshAxes", [
  DeclarativeDistributedMetadata, DeclareOpInterfaceMethods<InferTypeOpInterface>,
  DeclareOpInterfaceMethods<MaybeTemporaryInterface>
]> {
  let description = [{Declares a new logical mesh axis,
                      which may or may not correspond to a physical mesh.}];
  let arguments = (ins I64Attr : $extent);
  let results = (outs LogicalMeshAxisType : $axis);
  let assemblyFormat = "$extent attr-dict `:` type($axis)";
  let hasCanonicalizer = 1;
}

def ReplicationAxisOp : DistributedOp<"ReplicationAxis", [
  PureDistributedMetadata, DeclareOpInterfaceMethods<InferTypeOpInterface>
]> {
  let description = [{Declares a new replication axis,
                      which is a logical mesh axis that is replicated across all
                          devices in the physical mesh.}];
  let arguments = (ins I64Attr : $extent);
  let results = (outs ReplicationAxisType : $axis);
  let assemblyFormat = "$extent attr-dict `:` type($axis)";
}

def DeviceLocalAxisOp : DistributedOp<"DeviceLocalAxis", [
  DeclarativeDistributedMetadata, DeclareOpInterfaceMethods<InferTypeOpInterface>
]> {
  let description = [{Declares a new device-local axis, marking that part of
                      the parallelism should be placed entirely within a
                          local device instead of being sharded across the mesh.
                      Deliberately opts out of Pure (see DeclarativeMetadataTrait,
                      and LogicalMeshAxesOp's identical choice): we want to be
                      able to carry tensor / operator axis provenance through them,
                      so they must never be CSE'd together --
                      identity is the SSA value itself, not its extent.}];
  let arguments = (ins I64Attr : $extent);
  let results = (outs DeviceLocalAxisType : $axis);
  let assemblyFormat = "$extent attr-dict `:` type($axis)";
  let hasCanonicalizer = 1;
}

def DistributedFunctionOp : DistributedOp<"DistributedFunction", [
  Symbol,
  SymbolName,
  SymbolVisibility,
  OpAsmOpInterface,
  SingleBlock,
  FunctionOpInterface
]> {
  let description = [{
    Function-like distributed region that can capture enclosing module SSA
    metadata (for example axis declarations). Unlike func.func, this op is not
    isolated from above. The function carries explicit partitioning axis
    operands and indexed sharding metadata for its inputs and outputs.

    Implements FunctionOpInterface so that Shardy utilities dispatching on
    that interface, such as looking up a block argument's sharding, treat
    this op's block arguments like a func.func's instead of falling back to
    the "unshardable argument" default meant for ops with no place to attach
    a per-argument sharding, like reduce bodies.

    Its arg_attrs/res_attrs/function_type fields already use the names
    FunctionOpInterface expects, so no renaming was needed to satisfy it.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$function_type,
    Variadic<FactorGroupType>:$partitioning_axes,
    IndexedTensorShardingPerValueAttr:$argument_shardings,
    IndexedTensorShardingPerValueAttr:$output_shardings,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    //===------------------------------------------------------------------===//
    // FunctionOpInterface Methods
    //===------------------------------------------------------------------===//

    ::mlir::Region *getCallableRegion() { return &getBody(); }

    ::mlir::ArrayRef<::mlir::Type> getArgumentTypes() {
      return getFunctionType().getInputs();
    }

    ::mlir::ArrayRef<::mlir::Type> getResultTypes() {
      return getFunctionType().getResults();
    }
  }];
}

def DistributedCallOp : DistributedOp<"DistributedCall", [
  CallOpInterface,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  DeclareOpInterfaceMethods<PartitioningAnchorOpInterface>,
  AttrSizedOperandSegments
]> {
  let description = [{
    Calls a distributed.DistributedFunction. Like DistributedKernelOp, this op
    is the local/global boundary: $arguments/$returns are at LOCAL (per-device
    shard) scope, while the callee's block arguments and yielded values are at
    GLOBAL (full-tensor) scope. Each corresponding pair must differ by exactly
    the product of that dimension's declared partitioning-axis factor extents.

    Each partitioning_axes operand is one logical axis; the indexed shardings
    refer to this ordered list, exactly as in DistributedKernelOp. Every call
    site of one callee names the same axes, since the callee's own argument
    and result shardings are shared by all of them.

    A call is never part of a kernel, so any communication needed to reach the
    callee's argument shardings stays visible in the caller.
  }];
  let arguments = (ins FlatSymbolRefAttr:$callee,
                       Variadic<AnyType>:$arguments,
                       Variadic<FactorGroupType>:$partitioning_axes,
                       IndexedTensorShardingPerValueAttr:$argument_shardings,
                       IndexedTensorShardingPerValueAttr:$output_shardings,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>:$returns);
  let hasVerifier = 1;
  let assemblyFormat = [{$callee custom<VariadicWithTypes>($arguments, type($arguments)) $argument_shardings `\n` ` ` ` ` `->` custom<ParenTypes>(type($returns)) $output_shardings `\n` ` ` ` ` `axes` custom<VariadicWithTypes>($partitioning_axes, type($partitioning_axes)) attr-dict}];
  let extraClassDeclaration = [{
    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<::mlir::SymbolRefAttr>("callee");
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee) {
      (*this)->setAttr("callee", ::llvm::cast<::mlir::SymbolRefAttr>(callee));
    }
    ::mlir::Operation::operand_range getArgOperands() { return getArguments(); }
    ::mlir::MutableOperandRange getArgOperandsMutable() {
      return getArgumentsMutable();
    }
  }];
}

def DistributedKernelOp : DistributedOp<"DistributedKernel", [
  SingleBlock, AttrSizedOperandSegments,
  DeclareOpInterfaceMethods<PartitioningAnchorOpInterface>
]> {
  let description = [{Contains a computation subgraph that will never internally
    create collectives no matter how the partitioning axes are chosen. The results
    may require a reduction after, as indicated by the unreduced axes on the
    output sharding attributes. Each partitioning_axes operand represents a unique
    logical partitioning axis; indexed sharding metadata refers to this ordered,
    unique axis list. The cluster-distributed-kernels pass establishes this
    invariant by assigning one index to each logical AxisSymbol. Operations in the
    body carry distributed.argument_shardings and distributed.output_shardings
    attributes with the same index space.

    Scope: $arguments/$returns (this op's own operand/result lists) are at
    LOCAL (per-device shard) scope, while the region's own block arguments
    and yielded values are at GLOBAL (full-tensor) scope -- this op is
    itself the local/global boundary, matching PartitioningAnchorOpInterface's
    role elsewhere in this dialect. The two are not required to be identical
    in type; verify() checks the real relationship between them (a
    corresponding operand/block-arg or result/yield pair's shapes must
    differ by exactly the product of that dimension's currently-declared
    partitioning-axis factor extents, per argument_shardings/output_shardings)
    instead.}];
  let hasCanonicalizer = 1;
  let arguments = (ins Variadic<AnyType> : $arguments,
                   Variadic<FactorGroupType> : $partitioning_axes,
                   IndexedTensorShardingPerValueAttr : $argument_shardings,
                   IndexedTensorShardingPerValueAttr : $output_shardings);
  let results = (outs Variadic<AnyType> : $returns);
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
  let assemblyFormat = [{custom<VariadicWithTypes>($arguments, type($arguments)) $argument_shardings `\n` ` ` ` ` `->` custom<ParenTypes>(type($returns)) $output_shardings `\n` ` ` ` ` `axes` custom<VariadicWithTypes>($partitioning_axes, type($partitioning_axes)) $body attr-dict}];
}



def DistributedYieldOp : DistributedOp<"DistributedYield", [Terminator]> {
  let description = [{
        Terminator for distributed functions and DistributedKernelOp bodies.
  }];
  let arguments = (ins Variadic<AnyType> : $returns);
  let assemblyFormat =
      "custom<VariadicWithTypes>($returns, type($returns)) attr-dict";
}

def DistributedAwait
    : DistributedOp<"Await",
                    [DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let description = [{
    Awaits a value that is being computed asynchronously
            .Extracts the value from an AsynchHandleType.This is a no -
        op if the value is already available.
  }];
  let arguments = (ins AsynchHandleType : $async_handle);
  let results = (outs AnyType : $value);
  let assemblyFormat =
      "$async_handle attr-dict `:` type($async_handle) `->` type($value)";
  let hasVerifier = 1;
}

// Rule of thumb established across this dialect for how two ops/edges at
// possibly-different local/global scope should communicate that fact:
//  1. If an op already implements PartitioningAnchorOpInterface (owns a
//     partitioning_axes-indexable operand/result list -- DistributedKernelOp,
//     a Cast op, AnchorPartitioningOp), read/attach the binding there
//     directly. Never introduce a second, separately-attached copy.
//  2. If a real shape change is genuinely needed between two scopes, use
//     CastGlobalToLocal/CastLocalToGlobal.
//  3. If two ops/edges meet at the same scope/shape with no owning op to
//     hang a binding on, use AnchorPartitioning.
def DistributedCastGlobalToLocalOp : DistributedOp<
    "CastGlobalToLocal", [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>,
                          DeclareOpInterfaceMethods<PartitioningAnchorOpInterface>]> {
  let description = [{Reinterprets one global tensor as its local shard:
    $input is at GLOBAL scope, $output is at LOCAL scope. The
    partitioning_axes operands are positional: operand i is the factor group
    partitioning tensor dimension i. The result type is inferred by dividing
    each static input dimension by the corresponding factor-group extent.

    Pure: CSE only ever merges instances with literally identical operands
    (same input value, same partitioning_axes values in the same order),
    which always mean the same reinterpretation.}];
  let arguments = (ins
    AnyTensor:$input,
    Variadic<FactorGroupType>:$partitioning_axes
  );
  let results = (outs AnyTensor:$output);
  let assemblyFormat =
      "$input `axes` custom<VariadicWithTypes>($partitioning_axes, type($partitioning_axes)) attr-dict `:` type($input) `->` type($output)";
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def DistributedCastLocalToGlobalOp : DistributedOp<
    "CastLocalToGlobal", [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>,
                          DeclareOpInterfaceMethods<PartitioningAnchorOpInterface>]> {
  let description = [{Reinterprets one local tensor shard as its global
    tensor: $input is at LOCAL scope, $output is at GLOBAL scope. The
    partitioning_axes operands are positional: operand i is the factor
    group partitioning tensor dimension i. The result type is inferred by
    multiplying each static input dimension by the corresponding factor-group
    extent.

    Pure: see DistributedCastGlobalToLocalOp's identical note.}];
  let arguments = (ins
    AnyTensor:$input,
    Variadic<FactorGroupType>:$partitioning_axes
  );
  let results = (outs AnyTensor:$output);
  let assemblyFormat =
      "$input `axes` custom<VariadicWithTypes>($partitioning_axes, type($partitioning_axes)) attr-dict `:` type($input) `->` type($output)";
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def AnchorPartitioningOp : DistributedOp<
    "AnchorPartitioning", [Pure, AllTypesMatch<["input", "output"]>,
                           DeclareOpInterfaceMethods<PartitioningAnchorOpInterface>]> {
  let description = [{Re-anchors a value's partitioning binding onto a new
    SSA edge with no shape change: $input and $output are always the SAME
    type (structurally enforced -- AllTypesMatch). This op does not itself
    distinguish local from global scope -- both sides are the identical
    scope; which scope that is comes from context (this value's own
    producer/consumers), not from this op. partitioning_axes here is pure
    metadata (which mesh/DeviceLocal factors this value's own dimensions
    would divide by if its never-materialized other-scope counterpart were
    ever needed) -- it never drives this op's own type the way it drives a
    Cast op's.

    Exists for edges where two ops meet at the same local/global scope but
    neither one already implements PartitioningAnchorOpInterface to hang the
    binding on directly (a chained distributed.Collective's reused await
    result, feeding another collective's input_object with no real scope
    change in between, is the motivating case). Never introduce one where
    the producer or consumer already self-describes via
    PartitioningAnchorOpInterface -- read the binding from there instead.}];
  let arguments = (ins
    AnyTensor:$input,
    Variadic<FactorGroupType>:$partitioning_axes
  );
  let results = (outs AnyTensor:$output);
  let assemblyFormat =
      "$input `axes` custom<VariadicWithTypes>($partitioning_axes, type($partitioning_axes)) attr-dict `:` type($input)";
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def DistributedCollectiveOp
    : DistributedOp<"Collective",
                    [DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let description = [{
  An operation representing reductions and resharding along multiple axes. Does not
        cover collective permutes and point-to-point communication.

        A collective operation happens over the mesh and tile axis, and maps input mesh/tile
        axis factors to output mesh/tile axis factors. Essentially, this is a
        reduce-transpose-reshape operation.

        Reductions are specified as different groups of axis factors to reduce over.
        Reductions take custom binary bodies as inline regions, which must be associative.
        Each group of reduction axes may have a different reduction body,
        but these must be commutative with each other: for now, use two distinct collectives
        when reductions cannot be fused.

        The transpose/reshape is specified as a mapping between non-reduced input/output axis factors.
        This mapping space can also include replicate(N) factors on either side: mapping an input axis
        to replicate means that you are asserting each device on that dimension contributes identical values,
        while mapping replicate to an output axis means you are cloning the result over that axis.

        Input and output meshes may differ; the axis.map + reduction groups
        define the remapping between mesh/tensor index spaces.

        Inputs:
        - input_object: a shaped tensor (tensor or memref).
        - input_mesh: the mesh axes (FactorGroup) that the input object is distributed over.
        - output_mesh: the mesh axes (FactorGroup) that the output object is distributed over.
        - reduction_groups: a list of FactorGroups to reduce over (pairwise disjoint).
        - reduction bodies: one single-block region per reduction group.
        - mapping: an axis.map value whose lhs/rhs groups encode the
          post-reduction input/output mapping.
        - output_type: the collective output tensor type in local indexing
          space. This may differ from the pre-collective producer-local type.

        Output:
        - An AsynchHandleType wrapping the output tensor type.

        Custom format:
        - Reductions are specified as (%axisgroup @reduction_function), and are
          collected by the parser into the reduction_groups list and
          reduction_functions attributes.
        - Mappings are specified via one axis.map SSA value.
  }];
  let arguments = (ins
        AnyTypeOf<[AnyTensor, AnyMemRef]>:$input_object,
        FactorGroupType:$input_mesh,
        FactorGroupType:$output_mesh,
        Variadic<FactorGroupType>:$reduction_groups,
        AxisMapType:$mapping,
        TypeAttrOf<AnyTensor>:$output_type
    );
  let results = (outs AsynchHandleType : $async_handle);
  let regions = (region VariadicRegion<SizedRegion<1>>:$reduction_bodies);
  let assemblyFormat =
      "$input_object `:` type($input_object) `on` $input_mesh `:` "
      "type($input_mesh) `to` $output_type `on` $output_mesh `:` "
      "type($output_mesh) `reduces` custom<VariadicWithTypes>($reduction_groups, type($reduction_groups)) `maps` $mapping `:` "
      "type($mapping) $reduction_bodies attr-dict";
  let hasVerifier = 1;
}

def DistributedManualComputationOp
    : DistributedOp<"ManualComputation", [SingleBlock]> {
  let description = [{This project's own stand-in for Shardy's
    sdy.manual_computation, which the Shardy lowering of a kernel translates
    it into: operands/results are at the enclosing kernel's declared shape,
    while the region's block arguments/yielded values are at the
    fully-divided-down local shape for whichever dimensions reference a
    manual axis. PerDeviceLowering wraps an op in this op where Shardy's own
    contiguous tiling would not match the op's declared layout.

    manual_axes indexes into the enclosing DistributedKernelOp's shared
    partitioning_axes list (this op has no partitioning_axes of its own),
    naming which slots the region computes with at already-divided-down local
    extent; none of their factors may be DeviceLocalAxisType/
    ReplicationAxisType, since those are never divided by
    Shardy anyway.}];
  let arguments = (ins
    Variadic<AnyTensor>:$inputs,
    DenseI64ArrayAttr:$manual_axes,
    IndexedTensorShardingPerValueAttr:$argument_shardings,
    IndexedTensorShardingPerValueAttr:$output_shardings
  );
  let results = (outs Variadic<AnyTensor>:$outputs);
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
  let assemblyFormat = [{custom<VariadicWithTypes>($inputs, type($inputs)) $argument_shardings `\n` ` ` ` ` `manual_axes` $manual_axes `\n` ` ` ` ` `->` custom<ParenTypes>(type($outputs)) $output_shardings $body attr-dict}];
}

// Derivation IR ops. Like LogicalMeshAxesOp, they aren't Pure and say nothing
// about their effects, so generic passes neither merge them nor erase them as
// dead: two boundary inputs over the same axes are still two tensors, and a
// term's output must keep its single tensor node, which a dead-code sweep
// could erase without the term.

def DerivationTensorOp : DistributedOp<"Tensor", [AttrSizedOperandSegments]> {
  let summary = "A tensor of derivation IR and its flat set of axes";
  let description = [{
    Gives a tensor of derivation IR its element type and axes:

      %x = distributed.Tensor axes(%nf : ..., %bf : ...)
             : !distributed.tensor<complex<f32>>
      %y = distributed.Tensor of %o axes(%kf : ..., %bf : ...)
             : !distributed.tensor<complex<f32>>

    - `axes` are axis factors of distributed.LogicalMeshAxes roots, a set
      with no order or layout. A whole axis is its full-extent, stride-1
      factor.
    - Without `of`, the tensor is a boundary input. With `of`, it is the
      output of a GrammarTerm, and every term output has exactly one such
      node.

    The axes must not share a digit, which is decided on the common atoms of
    their roots; factors whose cuts on one root don't nest have no common
    atoms and are rejected.
  }];
  let arguments = (ins
    Optional<TermOutputType>:$definition,
    Variadic<AxisFactorType>:$axes
  );
  let results = (outs DerivationTensorType:$tensor);
  let assemblyFormat = [{
    (`of` $definition^)? `axes` custom<VariadicWithTypes>($axes, type($axes))
    attr-dict `:` type($tensor)
  }];
  let hasVerifier = 1;
}

def GrammarTermOp : DistributedOp<"GrammarTerm", [AttrSizedOperandSegments]> {
  let summary = "An operator of the sharding rewrite grammar";
  let description = [{
    One grammar operator applied to derivation IR tensors, e.g. a DFT:

      %o = distributed.GrammarTerm "dft"(%x) axes(%ni : ..., %ki : ...)
             roles <([i])->([j]) {i=8, j=8}>
             : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
      %y = distributed.Tensor of %o axes(%kf : ..., %bf : ...)
             : !distributed.tensor<complex<f32>>

    - `kind` names the operator. What the operator computes, and how each of
      its axes may be sharded (its base signature), are looked up from the
      kind in the registries.
    - `axes` are the operator axes, each an axis.product of factors
      (major-first); a single digit is a one-factor product.
    - `roles` says how each input and output reads the operator axes: per
      tensor position (an input's or output's index), its logical dimensions
      as ordered lists of operator axes, letter i being operator axis i (see
      OperatorAxesAttr). This carries operator semantics, such as digit
      significance, that axis sets can't express.
    - `params` holds kind-specific parameters (e.g. an FFT direction). The
      verifier treats it as opaque.
    - Each output is a term_output, given its axes by its one
      distributed.Tensor node.

    An input's or output's batch is what its tensor carries beyond its role
    axes. The term doesn't see it: an output's batch is exactly the batch of
    the inputs it depends on, which the kind declares
    (GrammarKindEntry::dependence; by default every input). An input without
    some batch digit is broadcast over it.

    Tensors and operator axes are compared through the common atoms of all the
    factors in scope, so a tensor holding a whole axis contains a term's
    factor of it. The verifier checks that:
    - the roles have one tensor position per input and output, and one axis
      per operator axis, with the operator axis's extent;
    - the operator axes share no digit;
    - each tensor holds its role digits and no role digit of another tensor
      position;
    - each output's tensor holds exactly its role digits and the batch digits
      of the inputs it depends on;
    - the kind's own `verify`, if its registry entry has one.
  }];
  let arguments = (ins
    Variadic<DerivationTensorType>:$inputs,
    StrAttr:$kind,
    Variadic<FactorGroupType>:$axes,
    OperatorAxesAttr:$roles,
    OptionalAttr<DictionaryAttr>:$params
  );
  let results = (outs Variadic<TermOutputType>:$outputs);
  let assemblyFormat = [{
    $kind `(` $inputs `)` `axes` custom<VariadicWithTypes>($axes, type($axes))
    `roles` $roles (`params` $params^)? attr-dict `:`
    functional-type($inputs, $outputs)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    // Accessors for verified IR.

    // The factors of each operator axis, major-first.
    ::llvm::SmallVector<::llvm::SmallVector<::mlir::Value>>
    getOperatorAxisFactors();

    // The tensor node at a tensor position: the Tensor an input is, or the
    // one Tensor `of` an output.
    DerivationTensorOp getTensor(bool isOutput, int64_t tensorPosition);
  }];
}

def TermOp : DistributedOp<"Term", [Pure,
    DeclareOpInterfaceMethods<Sdy_ShardingRuleOpInterface>]> {
  let summary = "A grammar operator applied to program tensors";
  let description = [{
    One term of a derivation in program form: a grammar operator applied to
    ranked tensors in a kernel's body, which the per-device lowering lowers
    through its kind's base case like any other body op.

      %y = distributed.Term "dft"(%x) roles <([i, b])->([j, b]) {i=8, j=8, b=4}>
             : (tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>

    - `kind` names a registered operator, which the per-device lowering
      lowers through its kind's base case (a `lower` hook).
    - `roles` gives every dimension of every input and output as an ordered
      list of operator axes, as GrammarTerm's roles do for its role
      dimensions. A term's batch, which a GrammarTerm leaves to its tensors,
      is spelled out here as both-sided axes after the term's own role
      dimensions, so each tensor's rank is its number of role dimensions.
    - `params` holds kind-specific parameters, opaque to the verifier.

    The verifier checks that the kind is registered, that
    the roles have one tensor position per input and output, that each
    tensor's dimensions are its role dimensions, each of the size of its axes'
    product, and then the kind's own checks on the roles, with the batch
    dimensions following the kind's own.

    Its Shardy sharding rule, built from the roles and the kind's base
    signature, lets Shardy propagate through a term; the distributed passes
    read the roles directly instead.
  }];
  let arguments = (ins
    Variadic<AnyStaticShapeTensor>:$inputs,
    StrAttr:$kind,
    OperatorAxesAttr:$roles,
    OptionalAttr<DictionaryAttr>:$params
  );
  let results = (outs Variadic<AnyStaticShapeTensor>:$outputs);
  let assemblyFormat = [{
    $kind `(` $inputs `)` `roles` $roles (`params` $params^)? attr-dict `:`
    functional-type($inputs, $outputs)
  }];
  let hasVerifier = 1;
}
#endif // ENZYME_AD_JAX_DIALECT_DISTRIBUTED_OPS_TD
