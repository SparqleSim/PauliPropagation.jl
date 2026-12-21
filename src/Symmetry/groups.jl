### groups.jl
##
# Groups of site permutations as objects, merging under a group, and the `SymmetryMerge` gate that merges during a propagation.
# A permutation `perm` moves the Pauli on site `i` to site `perm[i]`.
##
###


"""
    AbstractSiteSymmetry

A finite group of permutations of the qubit sites.
A subtype defines `nqubits(G)` and `elements(G)`, all its permutations with the identity first.
It may override what is derived from them: `generators`, `grouporder`, `istrivial`, `canonicalform(G, TT)` and the stabilizer in subgroups.jl.
The concrete groups are `PermutationSymmetry`, `TranslationSymmetry`, `ReflectionSymmetry`, `SiteSymmetry` and `TrivialSymmetry`.
"""
abstract type AbstractSiteSymmetry end

# all site permutations of G, the identity first
function elements end
# whether G contains only the identity, so that merging under it does nothing
istrivial(G::AbstractSiteSymmetry) = grouporder(G) == 1
# the permutations that the invariance of a layer is checked against
generators(G::AbstractSiteSymmetry) = elements(G)[2:end]
# the number of elements, a BigInt for a PermutationSymmetry
grouporder(G::AbstractSiteSymmetry) = length(elements(G))
# a function mapping a Pauli string of type TT to a fixed representative of its orbit
canonicalform(G::AbstractSiteSymmetry, ::Type) = _lowestimagemapper(elements(G)[2:end])

function _checknqubits(G::AbstractSiteSymmetry, thing)
    if nqubits(G) != nqubits(thing)
        throw(ArgumentError(
            "The symmetry acts on $(nqubits(G)) qubits but the Pauli sum has $(nqubits(thing))."))
    end
    return nothing
end


## Merging under a group

# merge `thing` under G, without truncating
function _mergeunder!(G::AbstractSiteSymmetry, thing; thread::Bool)
    _checknqubits(G, thing)
    if !istrivial(G)
        symmetrymerge!(canonicalform(G, paulitype(thing)), thing; thread)
    end
    return thing
end

"""
    symmetrymerge!(G::AbstractSiteSymmetry, psum; thread=true)
    symmetrymerge(G::AbstractSiteSymmetry, psum; thread=true)

Merge the Pauli strings of `psum`, or of a propagation cache, that lie in the same orbit of the symmetry group `G`, in place or on a copy.
"""
symmetrymerge!(G::AbstractSiteSymmetry, psum::AbstractPauliSum; thread::Bool=true) = _mergeunder!(G, psum; thread)
# two methods, since one with a `Union` argument would be ambiguous with `symmetrymerge!(mapfunc, psum::AbstractPauliSum)`
symmetrymerge!(G::AbstractSiteSymmetry, prop_cache::AbstractPauliPropagationCache; thread::Bool=true) = _mergeunder!(G, prop_cache; thread)
symmetrymerge(G::AbstractSiteSymmetry, thing::Union{AbstractPauliSum,AbstractPauliPropagationCache}; thread::Bool=true) =
    symmetrymerge!(G, deepcopy(thing); thread)


## Merging as a gate

"""
    SymmetryMerge(group::AbstractSiteSymmetry, gate; heisenberg=nothing, converted=false)
    SymmetryMerge(group, gate, heisenberg[, converted])

A gate that applies `gate` and then merges the Pauli sum under `group`, one step of the plan that `symmetrycircuit` builds.
`gate` takes no parameter, as it is frozen with its angle or static, and the merge gate acts on every qubit, so no gate is moved past it.
The coefficients are truncated after the merge rather than at `gate`.
A relative threshold `min_rel_coeff` is a fraction of the largest coefficient after the merge, and a term budget `max_terms` counts the Pauli strings after the merge.
The size of the sum before the merge is counted as well, so `@countpaulis` holds two entries per merge gate.

A merge planned by `symmetrycircuit` records its picture as `heisenberg=true` or `false` and is refused in the other picture.
Its conversion to that picture sets `converted=true`, and a second conversion throws.
A merge made by hand has `heisenberg=nothing` and follows the circuit it is in.
`copy(merge)` returns the merge itself, with both settings.
"""
struct SymmetryMerge{G<:AbstractSiteSymmetry,T<:Gate} <: StaticGate
    group::G
    gate::T
    # the picture the merge was planned for, `nothing` for a merge made by hand
    heisenberg::Union{Bool,Nothing}
    # whether a planned merge was converted to its picture already
    converted::Bool

    function SymmetryMerge(group::G, gate::T, heisenberg::Union{Bool,Nothing}, converted::Bool=false) where {G<:AbstractSiteSymmetry,T<:Gate}
        if isparametrized(gate)
            throw(ArgumentError(
                "The gate of a `SymmetryMerge` takes no parameter; freeze it with its angle first."))
        end
        if converted && isnothing(heisenberg)
            throw(ArgumentError(
                "A converted merge needs a picture. Set heisenberg=true or false."))
        end
        return new{G,T}(group, gate, heisenberg, converted)
    end
end

SymmetryMerge(group::AbstractSiteSymmetry, gate::Gate; heisenberg::Union{Bool,Nothing}=nothing, converted::Bool=false) =
    SymmetryMerge(group, gate, heisenberg, converted)

Base.copy(merge::SymmetryMerge) = merge

# on every qubit, so that no gate is moved past a merge
PropagationBase.qinds(gate::SymmetryMerge) = 1:nqubits(gate.group)

# a merge reads the whole sum, so a layer holding a merge gate is not applied class by class
PropagationBase._appliesbyclass(::SymmetryMerge) = false

# The gate inside follows the picture like a bare gate.
# A planned merge is exact only after the gates it was planned to follow, so it is refused in the other picture and after a second conversion.
function _toheisenberg(gate::SymmetryMerge)
    _checkpicture(gate, true)
    return SymmetryMerge(gate.group, toheisenberg(gate.gate), gate.heisenberg, gate.heisenberg !== nothing)
end

function _toschrodinger(gate::SymmetryMerge)
    _checkpicture(gate, false)
    return SymmetryMerge(gate.group, toschrodinger(gate.gate), gate.heisenberg, gate.heisenberg !== nothing)
end

function _checkpicture(gate::SymmetryMerge, heisenberg::Bool)
    if isnothing(gate.heisenberg)
        # a merge made by hand follows the circuit
        return nothing
    elseif gate.heisenberg != heisenberg
        throw(ArgumentError(
            "This plan was built by `symmetrycircuit` with `heisenberg=$(gate.heisenberg)`; propagate it with `heisenberg=$(gate.heisenberg)`."))
    elseif gate.converted
        throw(ArgumentError(
            "This plan was converted to its picture already; pass the plan of `symmetrycircuit` to `propagate` as it is."))
    end
    return nothing
end

function Base.show(io::IO, merge::SymmetryMerge)
    print(io, "SymmetryMerge(", merge.group, ", ", merge.gate)
    if !isnothing(merge.heisenberg)
        print(io, "; heisenberg=", merge.heisenberg, ", converted=", merge.converted)
    end
    print(io, ")")
end

# We apply the gate with the coefficient criteria held back, record the size of the sum, map every string to its representative, and merge and truncate.
# A relative threshold or a term budget needs the coefficients of the merged sum, so the sum is then merged before it is truncated.
function PropagationBase.applymergetruncate!(gate::SymmetryMerge, prop_cache::AbstractPauliPropagationCache;
    min_abs_coeff::Real=1e-10, max_weight::Real=Inf, max_freq::Real=Inf, max_sins::Real=Inf,
    min_rel_coeff=nothing, max_terms=nothing, customtruncfunc=nothing, thread::Bool=true, kwargs...)

    _checknqubits(gate.group, prop_cache)
    applymergetruncate!(gate.gate, prop_cache; min_abs_coeff=0.0, max_weight, max_freq, max_sins, thread, kwargs...)
    PropagationBase._recordsize!(prop_cache)
    mapterms!(canonicalform(gate.group, paulitype(prop_cache)), prop_cache; thread)
    if isnothing(min_rel_coeff) && isnothing(max_terms)
        truncfunc = buildtruncfunc(prop_cache; min_abs_coeff, max_weight, max_freq, max_sins, customtruncfunc, thread)
        mergeandtruncate!(truncfunc, prop_cache; thread)
    else
        merge!(prop_cache; thread)
        truncate!(prop_cache; min_abs_coeff, max_weight, max_freq, max_sins, min_rel_coeff, max_terms, customtruncfunc, thread)
    end
    return
end


## The trivial group

"""
    TrivialSymmetry(nqubits)

The group containing only the identity, under which merging does nothing.
It is the stabilizer of a set of gates when no symmetry is left.
"""
struct TrivialSymmetry <: AbstractSiteSymmetry
    nqubits::Int
end

nqubits(G::TrivialSymmetry) = G.nqubits
elements(G::TrivialSymmetry) = [collect(1:G.nqubits)]
canonicalform(::TrivialSymmetry, ::Type) = identity
Base.show(io::IO, G::TrivialSymmetry) = print(io, "TrivialSymmetry($(G.nqubits))")


## The symmetric group and its Young subgroups

"""
    PermutationSymmetry(nqubits)
    PermutationSymmetry(nqubits, classes)

The group of all permutations of the `nqubits` sites, as for all-to-all connectivity.
Given `classes`, disjoint collections of sites, it is the subgroup that permutes the sites of each class among themselves.
The orbit of a Pauli string is fixed by how many `X`, `Y` and `Z` it has in each class, so the representative sorts each class as `X...X Y...Y Z...Z I...I`, and merging never lists the elements of the group.

# Example
```julia
psum = PauliSum(4)
add!(psum, [:Z, :X], [1, 4])
add!(psum, [:X, :Z], [2, 3])
symmetrymerge(PermutationSymmetry(4), psum)
>>> PauliSum(nqubits: 4, 1 Pauli term:
 2.0 * XZII
)
symmetrymerge(PermutationSymmetry(4, [[1, 2], [3, 4]]), psum)   # only swaps within {1,2} and {3,4}
>>> PauliSum(nqubits: 4, 2 Pauli terms:
 1.0 * XIZI
 1.0 * ZIXI
)
```
"""
struct PermutationSymmetry <: AbstractSiteSymmetry
    nqubits::Int
    # disjoint, each sorted and of length at least 2, ordered by their first sites
    classes::Vector{Vector{Int}}

    function PermutationSymmetry(nqubits::Integer, classes)
        if nqubits < 1
            throw(ArgumentError("Need at least one qubit, got $(nqubits)."))
        end
        cleaned = [sort!(collect(Int, class)) for class in classes]
        sites = reduce(vcat, cleaned; init=Int[])
        if !all(in(1:nqubits), sites)
            throw(ArgumentError("The classes $(classes) are not within 1:$(nqubits)."))
        end
        if !allunique(sites)
            throw(ArgumentError("The classes $(classes) overlap."))
        end
        filter!(class -> length(class) >= 2, cleaned)
        return new(Int(nqubits), sort!(cleaned; by=first))
    end
end

PermutationSymmetry(nqubits::Integer) = PermutationSymmetry(nqubits, (1:nqubits,))

nqubits(G::PermutationSymmetry) = G.nqubits
istrivial(G::PermutationSymmetry) = isempty(G.classes)
grouporder(G::PermutationSymmetry) = prod(factorial(big(length(class))) for class in G.classes; init=big(1))
elements(::PermutationSymmetry) = throw(ArgumentError(
    "The elements of a PermutationSymmetry are not listed; use `generators`."))

_isfullgroup(G::PermutationSymmetry) = length(G.classes) == 1 && length(G.classes[1]) == G.nqubits
_iscontiguous(sites::Vector{Int}) = last(sites) - first(sites) + 1 == length(sites)

function Base.show(io::IO, G::PermutationSymmetry)
    if _isfullgroup(G)
        print(io, "PermutationSymmetry($(G.nqubits))")
    else
        ranges = [_iscontiguous(c) ? "$(first(c)):$(last(c))" : string(c) for c in G.classes]
        print(io, "PermutationSymmetry($(G.nqubits), [", join(ranges, ", "), "])")
    end
end

# adjacent transpositions inside every class generate the Young subgroup
function generators(G::PermutationSymmetry)
    gens = Vector{Int}[]
    for class in G.classes, k in 1:length(class)-1
        perm = collect(1:G.nqubits)
        perm[class[k]], perm[class[k+1]] = class[k+1], class[k]
        push!(gens, perm)
    end
    return gens
end

# The representative sorts the Paulis inside each class as X...X Y...Y Z...Z I...I.
# The whole string and contiguous classes are sorted as bit blocks, other classes site by site.
function canonicalform(G::PermutationSymmetry, ::Type{TT}) where {TT<:PauliStringType}
    if _isfullgroup(G)
        return _permutationcanonicalform
    elseif all(_iscontiguous, G.classes)
        blocks = Tuple((first(class), last(class)) for class in G.classes)
        return pstr -> _permutationcanonicalform(pstr, blocks)
    else
        classes = G.classes
        return pstr -> _sortwithinclasses(pstr, classes)
    end
end

function _sortwithinclasses(pstr::TT, classes) where {TT<:PauliStringType}
    for sites in classes
        num_x = num_y = num_z = 0
        for site in sites
            pauli = _getpaulibits(pstr, site)
            num_x += pauli == TT(1)
            num_y += pauli == TT(2)
            num_z += pauli == TT(3)
        end
        for (k, site) in enumerate(sites)
            pauli = if k <= num_x
                TT(1)
            elseif k <= num_x + num_y
                TT(2)
            elseif k <= num_x + num_y + num_z
                TT(3)
            else
                TT(0)
            end
            pstr = _setpaulibits(pstr, pauli, site)
        end
    end
    return pstr
end


## Groups given by their elements

"""
    SiteSymmetry(nqubits, generators; maxorder=100_000)

The group of site permutations generated by `generators`, each a vector `perm` with `perm[i]` the image of site `i`.
All elements are listed, so this is meant for small groups such as point groups, products of translations and reflections, and the stabilizers inside a layer.

# Example
```julia
# the dihedral group of a ring of 6 sites: rotations and a reflection
G = SiteSymmetry(6, [[2, 3, 4, 5, 6, 1], [6, 5, 4, 3, 2, 1]])
```
"""
struct SiteSymmetry <: AbstractSiteSymmetry
    nqubits::Int
    # closed under composition, the identity first
    elements::Vector{Vector{Int}}

    function SiteSymmetry(nqubits::Integer, generators; maxorder::Integer=100_000)
        if nqubits < 1
            throw(ArgumentError("Need at least one qubit, got $(nqubits)."))
        end
        return new(Int(nqubits), _closure(nqubits, generators; maxorder))
    end

    # for an element list that is known to be closed, with the identity first
    SiteSymmetry(nqubits::Integer, elements::Vector{Vector{Int}}, ::Val{:closed}) = new(Int(nqubits), elements)
end

nqubits(G::SiteSymmetry) = G.nqubits
elements(G::SiteSymmetry) = G.elements
Base.show(io::IO, G::SiteSymmetry) = print(io, "SiteSymmetry($(G.nqubits), order $(grouporder(G)))")

"""
    ReflectionSymmetry(nqubits)
    ReflectionSymmetry(nx, ny; axes=(:x, :y))

The reflection group of a chain, with site `i` mapped to site `nqubits - i + 1`, or of an `nx` x `ny` grid with mirrors along the given axes.
These are the groups that `reflectionmerge` merges under.
"""
struct ReflectionSymmetry <: AbstractSiteSymmetry
    nx::Int
    ny::Int
    axes::Tuple{Vararg{Symbol}}
    elements::Vector{Vector{Int}}

    function ReflectionSymmetry(nx::Integer, ny::Integer; axes=(:x, :y))
        if nx < 1 || ny < 1
            throw(ArgumentError("Grid sizes must be positive, got nx=$(nx), ny=$(ny)."))
        end
        axes = if axes isa Symbol
            (axes,)
        else
            Tuple(axes)
        end
        return new(Int(nx), Int(ny), axes, _closure(nx * ny, _gridreflections(axes, nx, ny); maxorder=8))
    end
end

ReflectionSymmetry(nqubits::Integer) = ReflectionSymmetry(nqubits, 1; axes=:x)

nqubits(G::ReflectionSymmetry) = G.nx * G.ny
elements(G::ReflectionSymmetry) = G.elements

function Base.show(io::IO, G::ReflectionSymmetry)
    if G.ny == 1
        print(io, "ReflectionSymmetry($(G.nx))")
    else
        print(io, "ReflectionSymmetry($(G.nx), $(G.ny), axes=$(G.axes))")
    end
end


## Translations

"""
    TranslationSymmetry(nqubits)
    TranslationSymmetry(nx, ny)

The cyclic translations of a periodic chain, or of a periodic `nx` x `ny` grid with site `(x, y)` numbered `(y - 1) * nx + x` as in `rectangletopology`.
Merging uses the canonical form of `translationmerge`, and the stabilizers inside a layer are `SiteSymmetry` groups.
"""
struct TranslationSymmetry <: AbstractSiteSymmetry
    nx::Int
    ny::Int

    function TranslationSymmetry(nx::Integer, ny::Integer)
        if nx < 1 || ny < 1
            throw(ArgumentError("Grid sizes must be positive, got nx=$(nx), ny=$(ny)."))
        end
        return new(Int(nx), Int(ny))
    end
end

TranslationSymmetry(nqubits::Integer) = TranslationSymmetry(nqubits, 1)

nqubits(G::TranslationSymmetry) = G.nx * G.ny
grouporder(G::TranslationSymmetry) = nqubits(G)

function Base.show(io::IO, G::TranslationSymmetry)
    if G.ny == 1
        print(io, "TranslationSymmetry($(G.nx))")
    else
        print(io, "TranslationSymmetry($(G.nx), $(G.ny))")
    end
end

# the site permutation that shifts the grid by (dx, dy)
function _gridshift(G::TranslationSymmetry, dx::Integer, dy::Integer)
    perm = Vector{Int}(undef, nqubits(G))
    for site in 1:nqubits(G)
        x, y = _indextocoord(site, G.nx)
        perm[site] = _coordtoindex(mod1(x + dx, G.nx), mod1(y + dy, G.ny), G.nx)
    end
    return perm
end

elements(G::TranslationSymmetry) = [_gridshift(G, dx, dy) for dy in 0:G.ny-1 for dx in 0:G.nx-1]

function generators(G::TranslationSymmetry)
    gens = Vector{Int}[]
    if G.nx > 1
        push!(gens, _gridshift(G, 1, 0))
    end
    if G.ny > 1
        push!(gens, _gridshift(G, 0, 1))
    end
    return gens
end

function canonicalform(G::TranslationSymmetry, ::Type{TT}) where {TT<:PauliStringType}
    nq = nqubits(G)
    if G.ny == 1
        return pstr -> _translatetolowestinteger(pstr, nq)
    else
        nx, ny = G.nx, G.ny
        main_mask, wrap_mask = _computeshiftleftmasks(TT, nx, ny)
        return pstr -> _translatetolowestinteger(pstr, nx, ny, main_mask, wrap_mask)
    end
end
