### symmetry_utils.jl
##
# Grid helpers, site permutations acting on Pauli strings and the canonical forms built from them.
##
###


## Grid helpers

# site (x, y) of an nx x ny grid is qubit (y - 1) * nx + x, as in `rectangletopology`
_coordtoindex(x::Integer, y::Integer, nx::Integer) = (y - 1) * nx + x

function _indextocoord(ind::Integer, nx::Integer)
    y, x = divrem(ind - 1, nx)
    return x + 1, y + 1
end

function _checkgridsize(psum, nx::Integer, ny::Integer)
    if nqubits(psum) != nx * ny
        throw(ArgumentError(
            "Number of qubits $(nqubits(psum)) does not match grid size $(nx) x $(ny)."
        ))
    end
    return nothing
end


## Site permutations

# Moves the Pauli on site `perm[i]` to site `i`, with the bit offsets `2 * (perm[i] - 1)` given as `src_shifts`.
# This is `getpauli(pstr, perm)` with the offsets precomputed and the loop unrolled over a tuple.
@inline function _permutesites(pstr::TT, src_shifts::NTuple{N,Int}) where {TT,N}
    permuted = zero(TT)
    for ii in 1:N
        pauli = (pstr >> src_shifts[ii]) & TT(3)
        permuted |= pauli << (2 * (ii - 1))
    end
    return permuted
end

_permutationtoshifts(perm) = Tuple(2 * (site - 1) for site in perm)

# the lowest integer among a Pauli string and its images under a few permutations
function _lowestpermutationmapper(perms)
    all_src_shifts = Tuple(_permutationtoshifts(perm) for perm in perms)
    return pstr -> _lowestpermuted(pstr, pstr, all_src_shifts)
end

# a recursion over the tuple of shifts, so that the compiler unrolls it
@inline _lowestpermuted(pstr, lowest_pstr, ::Tuple{}) = lowest_pstr

@inline function _lowestpermuted(pstr, lowest_pstr, all_src_shifts::Tuple)
    lowest_pstr = min(lowest_pstr, _permutesites(pstr, first(all_src_shifts)))
    return _lowestpermuted(pstr, lowest_pstr, Base.tail(all_src_shifts))
end

# The shifts that move the Pauli on site `i` to site `perm[i]`, the action of a permutation in the groups.
# The shifts of `_permutationtoshifts(perm)` apply the inverse permutation, which the canonical forms may use, since a group contains every inverse.
_shiftsof(perm) = _permutationtoshifts(invperm(perm))

# the Pauli string with the Pauli on site `i` moved to site `perm[i]`
_permute(pstr::PauliStringType, perm) = _permutesites(pstr, _shiftsof(perm))

function _swapsites(pstr::TT, u::Integer, v::Integer) where {TT<:PauliStringType}
    pu = _getpaulibits(pstr, u)
    pv = _getpaulibits(pstr, v)
    pstr = _setpaulibits(pstr, pv, u)
    return _setpaulibits(pstr, pu, v)
end

function _checkpermutation(nq::Integer, perm)
    if length(perm) != nq || !isperm(perm)
        throw(ArgumentError("Expected a permutation of 1:$(nq), got $(perm)."))
    end
    return nothing
end

# all compositions of the given site permutations, the identity first
function _closure(nq::Integer, generators; maxorder::Integer)
    gens = [collect(Int, g) for g in generators]
    for g in gens
        _checkpermutation(nq, g)
    end
    identity_perm = collect(1:nq)
    elems = [identity_perm]
    found = Set{Vector{Int}}((identity_perm,))
    k = 1
    while k <= length(elems)
        for g in gens
            # (g ∘ e)(site) = g[e[site]]
            composed = g[elems[k]]
            if composed in found
                continue
            end
            push!(found, composed)
            push!(elems, composed)
            if length(elems) > maxorder
                throw(ArgumentError(
                    "The generated group has more than $(maxorder) elements; raise `maxorder`, " *
                    "or use `PermutationSymmetry` for the full symmetric group."))
            end
        end
        k += 1
    end
    return elems
end

# A function mapping a Pauli string to the lowest integer among itself and its images under `perms`, which with the identity form a group.
# A few permutations are unrolled at compile time, more go through a loop.
function _lowestimagemapper(perms)
    if isempty(perms)
        return identity
    elseif length(perms) <= 8
        return _lowestpermutationmapper(perms)
    else
        shifts = [_permutationtoshifts(perm) for perm in perms]
        return pstr -> _lowestimage(pstr, shifts)
    end
end

function _lowestimage(pstr::TT, shifts::Vector{NTuple{N,Int}}) where {TT,N}
    lowest = pstr
    for s in shifts
        lowest = min(lowest, _permutesites(pstr, s))
    end
    return lowest
end


## Reflections

# site i <-> site nq - i + 1
_chainreflection(nq::Integer) = collect(nq:-1:1)

# The reflection of an nx x ny grid as a site permutation.
# `flip_x` maps x to nx - x + 1, `flip_y` maps y to ny - y + 1, and both together rotate the grid by 180 degrees.
function _gridreflection(nx::Integer, ny::Integer; flip_x::Bool, flip_y::Bool)
    perm = Vector{Int}(undef, nx * ny)
    for ind in eachindex(perm)
        x, y = _indextocoord(ind, nx)
        src_x = if flip_x
            nx - x + 1
        else
            x
        end
        src_y = if flip_y
            ny - y + 1
        else
            y
        end
        perm[ind] = _coordtoindex(src_x, src_y, nx)
    end
    return perm
end

# the reflections of the grid along `axes` and, for both axes, their product
function _gridreflections(axes, nx::Integer, ny::Integer)
    axes = if axes isa Symbol
        (axes,)
    else
        Tuple(axes)
    end
    if isempty(axes) || any(axis -> axis ∉ (:x, :y), axes)
        throw(ArgumentError("Reflection axes must be :x, :y or both. Got $(axes)."))
    end

    flip_x = :x in axes
    flip_y = :y in axes
    perms = Vector{Int}[]
    if flip_x
        push!(perms, _gridreflection(nx, ny; flip_x=true, flip_y=false))
    end
    if flip_y
        push!(perms, _gridreflection(nx, ny; flip_x=false, flip_y=true))
    end
    if flip_x && flip_y
        push!(perms, _gridreflection(nx, ny; flip_x=true, flip_y=true))
    end
    return perms
end


## Permutations of the sites

# The representative under all permutations of the sites is the sorted string X...X Y...Y Z...Z I...I.
# It is assembled from masks, so its cost does not grow with the number of qubits.
function _permutationcanonicalform(pstr::TT) where {TT<:PauliStringType}
    if pstr == 0
        return pstr
    end

    num_x = countx(pstr)
    num_y = county(pstr)
    num_z = countz(pstr)

    x_mask = alternatingmask(pstr)  # ...0101 = XXX...
    y_mask = x_mask << 1            # ...1010 = YYY...

    xs = x_mask & _paulimask(TT, num_x)
    ys = (y_mask & _paulimask(TT, num_y)) << (2 * num_x)
    zs = _paulimask(TT, num_z) << (2 * (num_x + num_y))

    return xs | ys | zs
end

# The same representative within each of the contiguous site blocks `(lo, hi)`.
# Empty blocks, with `hi < lo`, are skipped, and sites in no block keep their Pauli.
function _permutationcanonicalform(pstr::TT, blocks) where {TT<:PauliStringType}
    canonical = pstr
    for (lo, hi) in blocks
        if hi >= lo
            # the Paulis of the block, shifted to the first sites
            block_paulis = _getpaulibits(pstr, lo, hi)
            sorted_block = _permutationcanonicalform(block_paulis) << _bitshiftfromsiteindex(lo)
            canonical = (canonical & ~_pauliwindowmask(TT, lo, hi)) | sorted_block
        end
    end
    return canonical
end

# the blocks must be ordered, contiguous and cover all qubits, or sites would be dropped or counted twice
function _checkblocks(nq::Integer, blocks)
    next_site = 1
    for (lo, hi) in blocks
        if lo != next_site
            throw(ArgumentError(
                "Blocks must be contiguous and ordered: expected a block starting at site $(next_site), got ($(lo), $(hi))."))
        end
        if hi < lo - 1
            throw(ArgumentError("Invalid block ($(lo), $(hi))."))
        end
        next_site = hi + 1
    end
    if next_site != nq + 1
        throw(ArgumentError("Blocks $(blocks) do not cover all $(nq) qubits."))
    end
    return nothing
end
