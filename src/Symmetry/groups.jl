### groups.jl
##
# Groups of site permutations, the merging of Pauli strings under them, and the `SymmetryMerge` gate that merges during a propagation.
# A permutation `perm` moves the Pauli on site `i` to site `perm[i]`.
# The orbit of a Pauli string is the set of its images under all permutations of the group.
##
###


"""
    AbstractSiteSymmetry

A group of permutations of the qubits, for merging the Pauli strings that it maps onto each other.
A new group defines `nqubits(G)` and `elements(G)`, all of its permutations with the identity first.
It can overload `generators(G)`, `canonicalform(G, TT)` and `orbitsize(G, TT)` where it has a faster way than going through its elements.
"""
abstract type AbstractSiteSymmetry end

function elements end

# permutations that generate the group
generators(G::AbstractSiteSymmetry) = elements(G)[2:end]

istrivial(G::AbstractSiteSymmetry) = length(elements(G)) == 1

# Returns the function that maps a Pauli string of type TT to the representative of its orbit, the lowest integer in it.
function canonicalform(G::AbstractSiteSymmetry, ::Type{TT}) where {TT}
    moves = [_sitemoves(TT, perm) for perm in elements(G)]
    return pstr -> minimum(perm_moves -> _permutesites(pstr, perm_moves), moves)
end

# Returns the function that counts the Pauli strings in the orbit of a Pauli string of type TT.
# The permutations reach each of them equally often, which is how often they leave the Pauli string as it is.
function orbitsize(G::AbstractSiteSymmetry, ::Type{TT}) where {TT}
    moves = [_sitemoves(TT, perm) for perm in elements(G)]
    return pstr -> length(moves) ÷ count(perm_moves -> _permutesites(pstr, perm_moves) == pstr, moves)
end


## Merging under a group

"""
    symmetrymerge(G::AbstractSiteSymmetry, psum::AbstractPauliSum; thread=true)
    symmetrymerge!(G::AbstractSiteSymmetry, psum::AbstractPauliSum; thread=true)

Merge the Pauli strings of `psum`, or of a propagation cache, that the symmetry group `G` maps onto each other.

# Example
```julia
psum = PauliSum(4)
add!(psum, [:Z, :X], [1, 4])
add!(psum, [:X, :Z], [2, 3])
symmetrymerge(PermutationSymmetry(4), psum)
>>> PauliSum(nqubits: 4, 1 Pauli term:
 2.0 * XZII
)
```
"""
function symmetrymerge!(G::AbstractSiteSymmetry, prop_cache::AbstractPauliPropagationCache; thread::Bool=true)
    _checknqubits(G, prop_cache)
    return symmetrymerge!(canonicalform(G, paulitype(prop_cache)), prop_cache; thread)
end

"""
    SymmetryMerge(G::AbstractSiteSymmetry)

A gate that merges the Pauli strings that the symmetry group `G` maps onto each other, wherever it is placed in a circuit.
This is exact where the rest of the circuit and the state are symmetric under `G`, for example between the steps of a Trotter circuit.
`symmetrypropagate` places these gates by itself.
"""
struct SymmetryMerge{G<:AbstractSiteSymmetry} <: StaticGate
    group::G
end

Base.show(io::IO, gate::SymmetryMerge) = print(io, "SymmetryMerge($(gate.group))")

PropagationBase.qinds(gate::SymmetryMerge) = 1:nqubits(gate.group)

# a merge reads the whole sum
PropagationBase._appliesbyclass(::SymmetryMerge) = false

# a merge is the same in both pictures
_toschrodinger(gate::SymmetryMerge) = gate

_isrewindable(::SymmetryMerge) = false

# the Pauli strings that become equal here are merged like those of any other gate
function PropagationBase.applytoall!(gate::SymmetryMerge, prop_cache::AbstractPauliPropagationCache; thread::Bool=true, kwargs...)
    _checknqubits(gate.group, prop_cache)
    return mapterms!(canonicalform(gate.group, paulitype(prop_cache)), prop_cache; thread)
end

function _checknqubits(G::AbstractSiteSymmetry, thing)
    if nqubits(G) != nqubits(thing)
        throw(ArgumentError("The symmetry acts on $(nqubits(G)) qubits but the Pauli sum has $(nqubits(thing))."))
    end
end


## Translations and reflections

"""
    TranslationSymmetry(nqubits)
    TranslationSymmetry(nx, ny)
    TranslationSymmetry(nx, ny, nz, ...)

The translations of a periodic chain, or of a periodic grid in any dimension.
The first coordinate of the grid runs fastest over the qubits, as in `rectangletopology`.
"""
struct TranslationSymmetry{N} <: AbstractSiteSymmetry
    dims::NTuple{N,Int}
end

TranslationSymmetry(dims::Integer...) = TranslationSymmetry(Int.(dims))

nqubits(G::TranslationSymmetry) = prod(G.dims)

Base.show(io::IO, G::TranslationSymmetry) = print(io, "TranslationSymmetry(", join(G.dims, ", "), ")")

elements(G::TranslationSymmetry) = [_translation(G, Tuple(position) .- 1) for position in vec(CartesianIndices(G.dims))]

# the translations by one site along every axis
generators(G::TranslationSymmetry{N}) where {N} = [_translation(G, ntuple(==(axis), N)) for axis in 1:N]

_translation(G::TranslationSymmetry, offsets) = vec(circshift(LinearIndices(G.dims), .-offsets))

function canonicalform(G::TranslationSymmetry{N}, ::Type{TT}) where {N,TT}
    shifts = ntuple(axis -> _axisshift(G, TT, axis), N)
    return pstr -> _lowesttranslation(pstr, shifts)
end

# What moves all Paulis by one site towards the first sites of an axis, where those on the first sites move to the last ones.
function _axisshift(G::TranslationSymmetry, ::Type{TT}, axis) where {TT}
    first_sites, other_sites = zero(TT), zero(TT)
    for (site, position) in enumerate(CartesianIndices(G.dims))
        if position[axis] == 1
            first_sites |= _pauliwindowmask(TT, site, site)
        else
            other_sites |= _pauliwindowmask(TT, site, site)
        end
    end
    n_sites = G.dims[axis]
    down = 2 * prod(G.dims[1:axis-1])
    # unsigned, because a shift by an amount that can be negative is slower
    return (; n_sites, first_sites, other_sites, down=UInt32(down), up=UInt32(down * (n_sites - 1)))
end

# The lowest integer among all translations of the Pauli string along the axes that `shifts` are for.
function _lowesttranslation(pstr::PauliStringType, shifts::Tuple)
    shift = first(shifts)
    lowest_pstr = pstr
    for _ in 1:shift.n_sites
        lowest_pstr = min(lowest_pstr, _lowesttranslation(pstr, Base.tail(shifts)))
        pstr = ((pstr & shift.other_sites) >> Int(shift.down)) | ((pstr & shift.first_sites) << Int(shift.up))
    end
    return lowest_pstr
end

_lowesttranslation(pstr::PauliStringType, ::Tuple{}) = pstr

# On a chain, only one Pauli at a time moves to the other end, which is faster to set by itself.
function canonicalform(G::TranslationSymmetry{1}, ::Type{TT}) where {TT}
    nq = nqubits(G)
    return pstr -> _lowestchaintranslation(pstr, nq)
end

function _lowestchaintranslation(pstr::PauliStringType, nq)
    lowest_pstr = pstr
    for _ in 1:nq
        lowest_pstr = min(lowest_pstr, pstr)
        pstr = setpauli(_paulishiftright(pstr), getpauli(pstr, 1), nq)
    end
    return lowest_pstr
end

"""
    ReflectionSymmetry(nqubits)
    ReflectionSymmetry(nx, ny; axes=1:2)
    ReflectionSymmetry(nx, ny, nz, ...; axes=1:ndims)

The reflection of a chain, or the reflections of a grid in any dimension along each of the given `axes`, which are all of them by default.
The first coordinate of the grid runs fastest over the qubits, as in `rectangletopology`, so `axes=1` reverses the qubits of every row.
"""
struct ReflectionSymmetry{N} <: AbstractSiteSymmetry
    dims::NTuple{N,Int}
    axes::Vector{Int}

    function ReflectionSymmetry(dims::Integer...; axes=1:length(dims))
        if isempty(axes) || !issubset(axes, 1:length(dims))
            throw(ArgumentError("The reflection axes must be within 1:$(length(dims)). Got $(axes)."))
        end
        return new{length(dims)}(dims, Int[axes...])
    end
end

nqubits(G::ReflectionSymmetry) = prod(G.dims)

Base.show(io::IO, G::ReflectionSymmetry) = print(io, "ReflectionSymmetry(", join(G.dims, ", "), "; axes=$(G.axes))")

# the reflections along every axis, combined in all possible ways
function elements(G::ReflectionSymmetry)
    perms = [collect(1:nqubits(G))]
    for reflection in generators(G)
        append!(perms, [perm[reflection] for perm in perms])
    end
    # an axis with a single site has no reflection of its own
    return unique!(perms)
end

generators(G::ReflectionSymmetry) = [vec(reverse(LinearIndices(G.dims); dims=axis)) for axis in G.axes]


## Other groups

"""
    SiteSymmetry(nqubits, generators)

The group of all permutations of the qubits that `generators` can be combined to, each a vector `perm` that maps site `i` to `perm[i]`.
All of its elements are listed, so it is meant for small groups.

# Example
```julia
# the rotations of a 3 by 3 grid by 90 degrees
rotations = SiteSymmetry(9, [[3, 6, 9, 2, 5, 8, 1, 4, 7]])
```
"""
struct SiteSymmetry <: AbstractSiteSymmetry
    nqubits::Int
    elements::Vector{Vector{Int}}

    function SiteSymmetry(nqubits::Integer, generators)
        for perm in generators
            if length(perm) != nqubits || !isperm(perm)
                throw(ArgumentError("Expected a permutation of 1:$(nqubits), got $(perm)."))
            end
        end
        elements = [collect(1:nqubits)]
        found = Set(elements)
        # the list grows while we go through it, until no generator leads to a new permutation
        for element in elements, perm in generators
            product = perm[element]
            if !(product in found)
                push!(found, product)
                push!(elements, product)
            end
            if length(elements) > _MAX_ELEMENTS
                throw(ArgumentError("The group has more than $(_MAX_ELEMENTS) elements. Use `PermutationSymmetry` for all permutations of many qubits."))
            end
        end
        return new(nqubits, elements)
    end

    # the group of elements that are known to be all of its elements, with the identity first
    global _listedsymmetry(nqubits, elements) = new(nqubits, elements)
end

const _MAX_ELEMENTS = 100_000

nqubits(G::SiteSymmetry) = G.nqubits
elements(G::SiteSymmetry) = G.elements

Base.show(io::IO, G::SiteSymmetry) = print(io, "SiteSymmetry($(G.nqubits) qubits, $(length(G.elements)) elements)")

"""
    CombinedSymmetry(G1, G2, ...)

The group of all products of the elements of the given groups, such as the translations and reflections of a lattice.
Merging is fastest with the translations as the first group.

# Example
```julia
torus = CombinedSymmetry(TranslationSymmetry(7, 8), ReflectionSymmetry(7, 8))
```
"""
struct CombinedSymmetry{G1<:AbstractSiteSymmetry,G2<:AbstractSiteSymmetry} <: AbstractSiteSymmetry
    first::G1
    second::G2

    function CombinedSymmetry(first::G1, second::G2) where {G1<:AbstractSiteSymmetry,G2<:AbstractSiteSymmetry}
        if nqubits(first) != nqubits(second)
            throw(ArgumentError("The symmetries act on $(nqubits(first)) and $(nqubits(second)) qubits."))
        end
        G = new{G1,G2}(first, second)
        # a product followed by an element of the first group is a product again, so only the second group is checked
        products = Set(elements(G))
        if !all(perm[product] in products for perm in generators(second) for product in products)
            throw(ArgumentError("The products of the elements of $(first) and $(second) are not a group. Use `SiteSymmetry` with the generators of both."))
        end
        return G
    end
end

CombinedSymmetry(G1, G2, G3, others...) = CombinedSymmetry(CombinedSymmetry(G1, G2), G3, others...)

nqubits(G::CombinedSymmetry) = nqubits(G.first)

Base.show(io::IO, G::CombinedSymmetry) = print(io, "CombinedSymmetry($(G.first), $(G.second))")

# a permutation of the second group followed by one of the first
elements(G::CombinedSymmetry) = unique(perm1[perm2] for perm2 in elements(G.second) for perm1 in elements(G.first))

generators(G::CombinedSymmetry) = [generators(G.first); generators(G.second)]

# the lowest of the representatives that the first group gives the images under the second
function canonicalform(G::CombinedSymmetry, ::Type{TT}) where {TT}
    first_canonical = canonicalform(G.first, TT)
    moves = [_sitemoves(TT, perm) for perm in elements(G.second)]
    return pstr -> minimum(perm_moves -> first_canonical(_permutesites(pstr, perm_moves)), moves)
end


## All permutations

"""
    PermutationSymmetry(nqubits)
    PermutationSymmetry(nqubits, classes)

All permutations of the qubits, as with all-to-all connectivity, or only those that permute the sites within each of the disjoint `classes`.

# Example
```julia
# two species of three qubits each
species = PermutationSymmetry(6, [1:3, 4:6])
```
"""
struct PermutationSymmetry <: AbstractSiteSymmetry
    nqubits::Int
    classes::Vector{Vector{Int}}

    function PermutationSymmetry(nqubits::Integer, classes=(1:nqubits,))
        classes = [sort!(collect(Int, class)) for class in classes]
        sites = reduce(vcat, classes; init=Int[])
        if !allunique(sites) || !issubset(sites, 1:nqubits)
            throw(ArgumentError("The classes $(classes) must be disjoint and within 1:$(nqubits)."))
        end
        # a class of one site permutes nothing
        return new(nqubits, sort!(filter!(class -> length(class) > 1, classes)))
    end
end

nqubits(G::PermutationSymmetry) = G.nqubits
istrivial(G::PermutationSymmetry) = isempty(G.classes)

elements(::PermutationSymmetry) = throw(ArgumentError(
    "The elements of a `PermutationSymmetry` are too many to list. Use a `SiteSymmetry` for a small group of permutations."))

# the swaps of neighboring sites in every class
generators(G::PermutationSymmetry) = [_swap(G, class[index], class[index+1]) for class in G.classes for index in 1:length(class)-1]

function _swap(G::PermutationSymmetry, site1::Integer, site2::Integer)
    perm = collect(1:G.nqubits)
    perm[site1], perm[site2] = site2, site1
    return perm
end

# The representative has the Paulis of every class sorted as X...X Y...Y Z...Z I...I.
function canonicalform(G::PermutationSymmetry, ::Type{TT}) where {TT}
    masks = [_prefixmasks(TT, class) for class in G.classes]
    return pstr -> _sortwithinclasses(pstr, masks)
end

function _sortwithinclasses(pstr::PauliStringType, class_masks)
    low_bits = alternatingmask(pstr)
    for masks in class_masks
        class_mask = last(masks)
        paulis = pstr & class_mask
        num_x, num_y, num_z = countx(paulis), county(paulis), countz(paulis)
        xs = masks[num_x+1]
        ys = masks[num_x+num_y+1] & ~xs
        zs = masks[num_x+num_y+num_z+1] & ~(xs | ys)
        # X is 01, Y is 10 and Z is 11
        sorted = ((xs | zs) & low_bits) | ((ys | zs) & ~low_bits)
        pstr = (pstr & ~class_mask) | sorted
    end
    return pstr
end

# the masks of the first 0, 1, 2, ... sites of a class
function _prefixmasks(::Type{TT}, class) where {TT}
    masks = [zero(TT)]
    for site in class
        push!(masks, last(masks) | _pauliwindowmask(TT, site, site))
    end
    return masks
end

# The number of ways to place the Paulis of every class on its sites, a float because it can be large.
function orbitsize(G::PermutationSymmetry, ::Type{TT}) where {TT}
    masks = [_prefixmasks(TT, class) for class in G.classes]
    return pstr -> _countplacements(pstr, masks)
end

function _countplacements(pstr::PauliStringType, class_masks)
    n_placements = 1.0
    for masks in class_masks
        paulis = pstr & last(masks)
        n_free = length(masks) - 1
        for n in (countx(paulis), county(paulis), countz(paulis))
            n_placements *= Float64(binomial(big(n_free), n))
            n_free -= n
        end
    end
    return n_placements
end
