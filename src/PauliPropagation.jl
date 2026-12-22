module PauliPropagation

using LinearAlgebra

# for the VectorPauliSum operations
using AcceleratedKernels
const AK = AcceleratedKernels
using Base.Threads

include("./Base/Base.jl")
using .PropagationBase
# the coefficient test of the truncations, which the coefficient types of this package extend
using .PropagationBase: truncatemincoeff


include("./PauliDataTypes/PauliDataTypes.jl")
export
    PauliString,
    PauliSum,
    VectorPauliSum,
    nqubits,
    paulis,
    coefficients,
    paulitype,
    coefftype,
    numcoefftype,
    getcoeff,
    topaulistrings,
    convertcoefftype,
    norm,
    add!,
    set!,
    push!,
    mult!,
    mapterms,
    mapterms!,
    mapcoeffs,
    mapcoeffs!,
    mapcoeffsbypair!,
    sortterms,
    sortterms!,
    sortcoeffs,
    sortcoeffs!,
    filterterms,
    filterterms!,
    filtercoeffs,
    filtercoeffs!,
    empty!,
    emptylike,
    similar

include("./PauliAlgebra/PauliAlgebra.jl")
export
    identitypauli,
    identitylike,
    inttosymbol,
    symboltoint,
    inttostring,
    ispauli,
    getpauli,
    setpauli,
    countweight,
    countxy,
    countyz,
    countx,
    county,
    countz,
    containsXorY,
    containsYorZ,
    pauliprod,
    commutes,
    commutator,
    trace,
    getinttype,
    NTupleInteger

include("PauliTransferMatrix/PauliTransferMatrix.jl")
export
    calculateptm,
    TransferMap,
    totransfermap

include("Gates/Gates.jl")
export
    Gate,
    ParametrizedGate,
    StaticGate,
    PauliRotation,
    GateLayer,
    PauliRotationLayer,
    torotationlayers,
    ImaginaryPauliRotation,
    CliffordGate,
    clifford_map,
    transposecliffordmap,
    reset_clifford_map!,
    createcliffordmap,
    composecliffordmaps,
    ParametrizedNoiseChannel,
    PauliNoise,
    DepolarizingNoise,
    DephasingNoise,
    AmplitudeDampingNoise,
    PauliXNoise,
    PauliYNoise,
    PauliZNoise,
    FrozenGate,
    freeze,
    TGate,
    TransferMapGate,
    tomatrix,
    toschrodinger,
    toheisenberg

include("Circuits/Circuits.jl")
export
    countparameters,
    getparameterindices,
    bricklayertopology,
    staircasetopology,
    rectangletopology,
    rectanglebricktopology,
    staircasetopology2d,
    ibmeagletopology,
    hardwareefficientcircuit,
    efficientsu2circuit,
    tfitrottercircuit,
    tiltedtfitrottercircuit,
    heisenbergtrottercircuit,
    su4circuit,
    qcnncircuit,
    appendSU4!,
    rxlayer!,
    rylayer!,
    rzlayer!,
    rxxlayer!,
    ryylayer!,
    rzzlayer!


include("Propagation/Propagation.jl")
export
    PropagationCache,
    AbstractPauliPropagationCache,
    mainsum,
    auxsum,
    capacity,
    propagate,
    extractsum!,
    propagate!,
    applymergetruncate!,
    applytoall!,
    apply,
    truncate,
    truncate!,
    buildtruncfunc,
    maxabscoeff,
    topkabscoeff,
    mapreducecoeffs,
    merge,
    merge!,
    mergeandtruncate!,
    mergefunc


# most exported function is from PropagationBase
export
    mcpropagate,
    mcpropagate!,
    applymergetruncateresample!,
    mcsample,
    mcsample!,
    mcapplytoall!,
    resample,
    resample!


include("countpaulis.jl")
export
    @countpaulis,
    @peakpaulis


include("PathProperties/PathProperties.jl")
export
    PathProperties,
    PauliFreqTracker,
    wrapcoefficients,
    unwrapcoefficients

include("truncations.jl")
export
    truncatedampingcoeff


include("stateoverlap.jl")
export
    overlapbyorthogonality,
    overlapwithzero,
    overlapwithplus,
    overlapwithones,
    overlapwithcomputational,
    overlapwithmaxmixed,
    overlapwithpaulisum,
    scalarproduct,
    filter,
    filter!,
    zerofilter,
    zerofilter!,
    plusfilter,
    plusfilter!,
    evaluateagainstdict,
    tonumber

include("gradient.jl")
export rewindgradient, rewindgradient!

include("numericalcertificates.jl")
export
    estimatemse,
    estimatemse!

include("MultiPauliSum/MultiPauliSum.jl")
export
    MultiPauliSum,
    MultiPauliPropagationCache,
    zones,
    nzones,
    zonesizes,
    zoneof

include("Symmetry/Symmetry.jl")
export
    symmetrymerge,
    symmetrymerge!,
    translationmerge,
    translationmerge!,
    reflectionmerge,
    reflectionmerge!,
    permutationmerge,
    permutationmerge!,
    PermutationSymmetry,
    TranslationSymmetry,
    ReflectionSymmetry,
    SiteSymmetry,
    CombinedSymmetry,
    SymmetryMerge,
    symmetrypropagate,
    symmetrypropagate!

include("Surrogate/Surrogate.jl")
export
    NodePathProperties,
    evaluate!,
    reset!

include("Visualization/Visualization.jl")
export
    PauliTreeTracker,
    TreeNode,
    TreeEdge,
    EVOLUTION_TREE,
    EVOLUTION_EDGES,
    reset_tree!,
    add_node!,
    add_edge!,
    create_child_tracker,
    format_pauli_string,
    export_to_graphviz,
    export_to_json,
    print_tree_summary,
    visualize_tree,
    propagate_with_tree_tracking

"""
    paulipropagation2yao(args...)

Convert PauliPropagation observables or circuits to Yao blocks.

Supported call patterns (when Yao/YaoBlocks is loaded):

- `paulipropagation2yao(pstr::PauliString)`
- `paulipropagation2yao(psum::AbstractPauliSum)`
- `paulipropagation2yao(n::Integer, circ, thetas)`

Load Yao or YaoBlocks first (`using Yao`).
"""
function paulipropagation2yao(args...)
    ext = Base.get_extension(PauliPropagation, :PauliPropagationYao)
    if ext === nothing
        error("Load Yao or YaoBlocks (`using Yao`) to use `paulipropagation2yao`.")
    end
    return ext.paulipropagation2yao(args...)
end

export paulipropagation2yao

# experimental Performance module
include("Performance/Performance.jl")

end
