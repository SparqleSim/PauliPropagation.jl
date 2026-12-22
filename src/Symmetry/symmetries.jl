### symmetries.jl
##
# This file contains functions to merge Pauli strings by symmetries.
# Currently it supports translations and reflections in any dimension, and permutations of the qubits.
##
###


"""
    symmetrymerge(mapfunc, psum::AbstractPauliSum; thread=true)
    symmetrymerge(mapfunc, prop_cache::AbstractPauliPropagationCache; thread=true)

Merge equivalent Pauli strings under a symmetry mapping, returning a copy.
Each Pauli string is transformed using `mapfunc(pstr)` to its canonical representative,
and identical representatives are combined.
`mapfunc` must be constant on symmetry orbits, i.e. equivalent Pauli strings must map to the same integer.
On array-backed sums, `thread=false` turns off multithreading, the same as in `propagate`.

# Example
```julia
psum = PauliSum(6)
add!(psum, :Z, 3)
add!(psum, :Z, 6)
# merge under 1D translations, the same as `translationmerge(psum)`
symmetrymerge(PauliPropagation.canonicalform(TranslationSymmetry(6), paulitype(psum)), psum)
```
"""
symmetrymerge(mapfunc::F, thing::Union{AbstractPauliSum,AbstractPauliPropagationCache}; thread::Bool=true) where {F} =
    symmetrymerge!(mapfunc, deepcopy(thing); thread)

"""
    symmetrymerge!(mapfunc, psum::AbstractPauliSum; thread=true)
    symmetrymerge!(mapfunc, prop_cache::AbstractPauliPropagationCache; thread=true)

In-place version of [`symmetrymerge`](@ref).
Returns the merged `psum` or `prop_cache`, which is the same object that was passed in.
"""
function symmetrymerge!(mapfunc::F, psum::AbstractPauliSum; thread::Bool=true) where {F}
    prop_cache = PropagationCache(psum)
    symmetrymerge!(mapfunc, prop_cache; thread)
    return extractsum!(prop_cache, psum)
end

function symmetrymerge!(mapfunc::F, prop_cache::AbstractPauliPropagationCache; thread::Bool=true) where {F}
    mapterms!(mapfunc, prop_cache; thread)
    return merge!(prop_cache; thread)
end


"""
    translationmerge(psum::AbstractPauliSum; thread=true)
    translationmerge(psum::AbstractPauliSum, nx::Integer, ny::Integer, ...; thread=true)

Shift and merge of a `psum`, or a propagation cache, in a system with translational symmetry: a periodic 1D chain, or a periodic grid of the given size.
This is `symmetrymerge` with a `TranslationSymmetry`.
```
psum = PauliSum(6)
add!(psum, :Z, 3)
add!(psum, :Z, 6)
translationmerge(psum)
>>> PauliSum(nqubits: 6, 1 Pauli term: 
 2.0 * ZIIIII
)
translationmerge(psum, 2, 3)
```
"""
function translationmerge(thing::Union{AbstractPauliSum,AbstractPauliPropagationCache}, dims::Integer...; thread::Bool=true)
    return translationmerge!(deepcopy(thing), dims...; thread)
end

"""
    translationmerge!(psum::AbstractPauliSum; thread=true)
    translationmerge!(psum::AbstractPauliSum, nx::Integer, ny::Integer, ...; thread=true)

In-place version of `translationmerge`.
"""
translationmerge!(thing; thread::Bool=true) = symmetrymerge!(TranslationSymmetry(nqubits(thing)), thing; thread)
translationmerge!(thing, dims::Integer...; thread::Bool=true) = symmetrymerge!(TranslationSymmetry(dims...), thing; thread)


"""
    reflectionmerge(psum::AbstractPauliSum; thread=true)
    reflectionmerge(psum::AbstractPauliSum, nx::Integer, ny::Integer, ...; axes=1:ndims, thread=true)

Merge a `psum`, or a propagation cache, in a system that is symmetric under the reflection of a 1D chain,
or of a grid of the given size along each of the given `axes`, which are all of them by default.
This is `symmetrymerge` with a `ReflectionSymmetry`.
"""
function reflectionmerge(thing::Union{AbstractPauliSum,AbstractPauliPropagationCache}, dims::Integer...; thread::Bool=true, kwargs...)
    return reflectionmerge!(deepcopy(thing), dims...; thread, kwargs...)
end

"""
    reflectionmerge!(psum::AbstractPauliSum; thread=true)
    reflectionmerge!(psum::AbstractPauliSum, nx::Integer, ny::Integer, ...; axes=1:ndims, thread=true)

In-place version of `reflectionmerge`.
"""
reflectionmerge!(thing; thread::Bool=true) = symmetrymerge!(ReflectionSymmetry(nqubits(thing)), thing; thread)
reflectionmerge!(thing, dims::Integer...; axes=1:length(dims), thread::Bool=true) =
    symmetrymerge!(ReflectionSymmetry(dims...; axes), thing; thread)


"""
    permutationmerge(psum::AbstractPauliSum; thread=true)

Merge a `psum`, or a propagation cache, in a system that is symmetric under all permutations of the qubits, as with all-to-all connectivity.
This is `symmetrymerge` with a `PermutationSymmetry`.
"""
permutationmerge(thing::Union{AbstractPauliSum,AbstractPauliPropagationCache}; thread::Bool=true) =
    permutationmerge!(deepcopy(thing); thread)

"""
    permutationmerge!(psum::AbstractPauliSum; thread=true)

In-place version of `permutationmerge`.
"""
permutationmerge!(thing; thread::Bool=true) = symmetrymerge!(PermutationSymmetry(nqubits(thing)), thing; thread)
