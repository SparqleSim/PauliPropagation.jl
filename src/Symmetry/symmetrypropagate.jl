### symmetrypropagate.jl
##
# Propagation that merges by a symmetry group as early as the circuit allows, and the backward sweep of `rewindgradient` that does the same.
#
# The circuit is taken as layers of commuting gates, each symmetric under the group G, so the sum can be merged under G between layers.
# Inside a layer of rotations it can be merged as well. Once some of the rotations are applied, the rest of the layer is still symmetric
# under their stabilizer, the permutations in G that map the applied rotations onto themselves.
##
###


"""
    symmetrypropagate(G::AbstractSiteSymmetry, circuit, psum, thetas=nothing; subgroups=true, reorder=true, kwargs...)
    symmetrypropagate!(G::AbstractSiteSymmetry, circuit, psum, thetas=nothing; subgroups=true, reorder=true, kwargs...)

Propagate `psum` through `circuit` as `propagate` does, and merge the Pauli strings that the symmetry group `G` maps onto each other along the way.
The result can be used for overlaps with states that are symmetric under `G`, and is exact for those without truncation.
Merging adds up the coefficients of up to as many Pauli strings as `G` has elements, so truncations by coefficient keep more of the sum than without it.

Gates that commute are gathered into layers, taking `GateLayer`s apart, and every layer must be symmetric under `G`, angles included.
The sum is merged after every layer.
With `subgroups=true`, it is also merged inside layers of Pauli rotations, under the part of `G` that the rotations applied so far leave.
This keeps the sum smallest but takes a pass over it for every such merge, so `subgroups=false` can be faster where a layer hardly grows the sum.
With `reorder=true`, the rotations of a layer are then ordered to keep the sum small on the way.
`kwargs` are passed on to `propagate`.

# Example
```julia
nq = 6
circuit = tfitrottercircuit(nq, 4; topology=bricklayertopology(nq; periodic=true))
thetas = fill(0.1, countparameters(circuit))
psum = PauliSum(nq)
for i in 1:nq
    add!(psum, :Z, i)
end
G = CombinedSymmetry(TranslationSymmetry(nq), ReflectionSymmetry(nq))
overlapwithzero(symmetrypropagate(G, circuit, psum, thetas)) ≈ overlapwithzero(propagate(circuit, psum, thetas))
>>> true
```
"""
function symmetrypropagate(G::AbstractSiteSymmetry, circuit, thing, thetas=nothing;
    heisenberg::Bool=true, subgroups::Bool=true, reorder::Bool=true, kwargs...)
    _checknqubits(G, thing)
    merging_circuit = _insertsymmetrymerges(G, circuit, thetas; heisenberg, subgroups, reorder)
    return propagate(merging_circuit, thing; heisenberg, kwargs...)
end

function symmetrypropagate!(G::AbstractSiteSymmetry, circuit, thing, thetas=nothing;
    heisenberg::Bool=true, subgroups::Bool=true, reorder::Bool=true, kwargs...)
    _checknqubits(G, thing)
    merging_circuit = _insertsymmetrymerges(G, circuit, thetas; heisenberg, subgroups, reorder)
    return propagate!(merging_circuit, thing; heisenberg, kwargs...)
end

# Returns the circuit, frozen with `thetas`, with a `SymmetryMerge` wherever the sum can be merged by the symmetry group `G`.
# It is valid in both pictures, and `heisenberg` is the one for which the rotations of a layer are ordered.
function _insertsymmetrymerges(G::AbstractSiteSymmetry, circuit, thetas=nothing; kwargs...)
    _, layer_circuits = _layerswithmerges(G, freeze(_takelayersapart(circuit, thetas)...); kwargs...)
    return reduce(vcat, layer_circuits; init=Gate[SymmetryMerge(G)])
end

# The layers of commuting gates, as the positions of their gates in `gates`, and a circuit for each of them that has the merges
# inside the layer and ends with the merge under `G`.
function _layerswithmerges(G::AbstractSiteSymmetry, gates; heisenberg::Bool=true, subgroups::Bool=true, reorder::Bool=true)
    if any(gate -> gate isa SymmetryMerge, gates)
        throw(ArgumentError("The circuit already has `SymmetryMerge` gates, so it can be passed to `propagate` as it is."))
    end

    layers = _commutinglayers(gates)
    layer_circuits = Vector{Gate}[]
    # the steps of a Trotter circuit repeat the same layers, whose merges are only planned once
    planned = Dict()
    for positions in layers
        layer = gates[positions]
        _checksymmetry(G, layer)
        if subgroups && all(_isrotation, layer)
            pstrs, angles = _pstrsandangles(getinttype(nqubits(G)), layer)
            if !haskey(planned, (pstrs, angles))
                planned[(pstrs, angles)] = _plansubgroups(G, pstrs, angles; reorder)
            end
            layer = _withsubgroupmerges(layer, planned[(pstrs, angles)]...)
            if heisenberg
                # the gates are applied from the back
                reverse!(layer)
            end
        end
        push!(layer_circuits, Gate[layer; SymmetryMerge(G)])
    end
    return layers, layer_circuits
end

# the gates and parameters of a circuit with its `GateLayer`s replaced by their gates
function _takelayersapart(circuit, params)
    circuit, params = PropagationBase._promotecircandparams(circuit, params)
    PropagationBase._checknumberofparams(circuit, params)
    gates = Gate[]
    for gate in circuit
        if gate isa GateLayer
            append!(gates, gate.gates)
        elseif gate isa FrozenGate{<:GateLayer}
            append!(gates, freeze(gate.gate.gates, gate.parameter))
        else
            push!(gates, gate)
        end
    end
    return gates, reduce(vcat, params; init=[])
end


## Merging inside a layer of rotations

# the generators of frozen rotations as integer Pauli strings, and their angles
_pstrsandangles(::Type{TT}, rotations) where {TT} =
    [_paulistringof(TT, _rotationof(gate)) for gate in rotations], [_angleof(gate) for gate in rotations]

# The order in which the rotations of a layer are applied, and the stabilizer after each of them but the last.
function _plansubgroups(G::AbstractSiteSymmetry, pstrs::Vector{TT}, angles; reorder::Bool) where {TT}
    order = collect(eachindex(pstrs))
    if reorder
        # The rotations of an orbit follow each other, so that the sum is merged under all of G in between.
        # Those on the first sites come first, where the representatives have their Paulis.
        # Orders were compared by the largest size of the sum.
        canonical = canonicalform(G, TT)
        sort!(order; by=index -> (~canonical(pstrs[index]), pstrs[index]))
    end

    stabilizers = AbstractSiteSymmetry[]
    for n_applied in 1:length(order)-1
        applied = order[1:n_applied]
        push!(stabilizers, _stabilizer(G, _totalangles(pstrs[applied], angles[applied])))
    end
    return order, stabilizers
end

function _withsubgroupmerges(layer, order, stabilizers)
    gates = Gate[]
    for (index, stabilizer) in zip(order, stabilizers)
        push!(gates, layer[index])
        if !istrivial(stabilizer)
            push!(gates, SymmetryMerge(stabilizer))
        end
    end
    push!(gates, layer[last(order)])
    return gates
end

# The permutations in G that map the rotations, a Dict from their Pauli strings to their angles, onto themselves.
function _stabilizer(G::AbstractSiteSymmetry, rotations::Dict)
    leaves_rotations(perm) = _mapsontoitself(rotations, perm)
    group_elements = elements(G)
    kept = filter(leaves_rotations, group_elements)
    if length(kept) == length(group_elements)
        # G may have a faster `canonicalform` than a list of its elements
        return G
    end
    return _listedsymmetry(nqubits(G), kept)
end

# For all permutations of the sites, we take those that are made of swaps that map the rotations onto themselves.
# Sites that can be swapped with the same site can be swapped with each other, so they form classes.
# There can be further permutations that exchange several sites at once, without which merging is still exact.
function _stabilizer(G::PermutationSymmetry, rotations::Dict)
    classes = Vector{Int}[]
    for class in G.classes
        subclasses = Vector{Int}[]
        for site in class
            is_swappable(subclass) = _mapsontoitself(rotations, _swap(G, site, first(subclass)))
            index = findfirst(is_swappable, subclasses)
            if isnothing(index)
                push!(subclasses, [site])
            else
                push!(subclasses[index], site)
            end
        end
        append!(classes, subclasses)
    end
    return PermutationSymmetry(G.nqubits, classes)
end

# Rotations by the same Pauli string add up to one.
function _totalangles(pstrs, angles)
    rotations = Dict{eltype(pstrs),eltype(angles)}()
    for (pstr, angle) in zip(pstrs, angles)
        rotations[pstr] = get(rotations, pstr, zero(angle)) + angle
    end
    return rotations
end

# whether the permutation maps every rotation to one that is there with the same angle
function _mapsontoitself(rotations::Dict{TT}, perm) where {TT}
    moves = _sitemoves(TT, perm)
    for (pstr, angle) in rotations
        image = _permutesites(pstr, moves)
        # most rotations stay in place under a swap
        if image != pstr
            image_angle = get(rotations, image, nothing)
            if isnothing(image_angle) || !_issameangle(angle, image_angle)
                return false
            end
        end
    end
    return true
end

# Angles can carry derivatives, which `==` compares and `isapprox` does not.
_issameangle(angle1, angle2) = angle1 == angle2
_issameangle(angle1::AbstractFloat, angle2::AbstractFloat) = isapprox(angle1, angle2; atol=1e-10)


## Symmetry of a layer

function _checksymmetry(G::AbstractSiteSymmetry, layer)
    is_symmetric = if all(_isrotation, layer)
        rotations = _totalangles(_pstrsandangles(getinttype(nqubits(G)), layer)...)
        perm -> _mapsontoitself(rotations, perm)
    else
        moved_layer(perm) = sort!([_movedgate(gate, perm) for gate in layer])
        perm -> moved_layer(perm) == moved_layer(1:nqubits(G))
    end

    for perm in generators(G)
        if !is_symmetric(perm)
            first_gate = first(layer)
            if first_gate isa FrozenGate
                first_gate = first_gate.gate
            end
            throw(ArgumentError(
                "The circuit is not symmetric under $(G). A layer of $(length(layer)) commuting gates, the first of them $(first_gate), " *
                "changes when every site i is moved to site perm[i] with perm = $(perm). " *
                "Either the qubits or the parameters of its gates do not match. " *
                "If the gates are only symmetric together with others, place `SymmetryMerge` gates by hand."))
        end
    end
end

# A gate with its qubits moved by `perm`: these qubits in ascending order, and the Pauli strings and coefficients that the gate makes of every Pauli string on them.
function _movedgate(gate, perm)
    qubits = perm[Int[qinds(gate)...]]
    moves = _sitemoves(UInt64, invperm(sortperm(qubits)))
    transfer_map = _localtransfermap(gate)
    action = Tuple{UInt64,UInt64,Float64}[]
    for paulis in 0:_ncolumns(transfer_map)-1
        for (new_paulis, coeff) in transfer_map[paulis]
            push!(action, (_permutesites(UInt64(paulis), moves), _permutesites(UInt64(new_paulis), moves), coeff))
        end
    end
    return sort!(qubits), sort!(action)
end


## The backward sweep of `rewindgradient`

# Does what `_backpropagate!` does, with the merges of the forward sweep.
# The overlap is the same for all Pauli strings of an orbit, so the dual coefficient of a representative stands for each of them.
# Gates and merges act on sums over orbits instead, so for them the dual coefficients are multiplied by the size of the orbit.
function _symmetrybackpropagate!(G::AbstractSiteSymmetry, circuit, cache, params; subgroups::Bool=true, reorder::Bool=true, thread::Bool=true, kwargs...)
    circuit, params = PropagationBase._promotecircandparams(circuit, params)
    gates, angles = _takelayersapart(circuit, params)
    frozen_gates = freeze(gates, angles)
    heisenberg = false
    layers, layer_circuits = _layerswithmerges(G, frozen_gates; heisenberg, subgroups, reorder)
    derivatives = zeros(length(gates))
    for (positions, layer_circuit) in zip(layers, layer_circuits)
        derivatives[positions] = _meanderivatives(G, frozen_gates[positions], cache; thread)
        _scaledual!(*, G, cache; thread)
        propagate!(layer_circuit, cache; heisenberg, thread, kwargs...)
        _scaledual!(/, G, cache; thread)
    end

    # the gradient has the shape of `params`, with a vector for a layer
    remaining = Iterators.Stateful(derivatives[isparametrized.(gates)])
    return [param isa Number ? popfirst!(remaining) : [popfirst!(remaining) for _ in param] for param in params]
end

# Multiplies or divides, with `op`, the dual coefficient of every Pauli string by the size of its orbit.
function _scaledual!(op::F, G::AbstractSiteSymmetry, cache; thread::Bool) where {F}
    orbit_size = orbitsize(G, paulitype(cache))
    scale(pstr, coeff) = _DualCoeff(coeff.coeff, op(coeff.dual, orbit_size(pstr)))
    return mapcoeffsbypair!(scale, cache; thread)
end

# The derivatives by the angles of the rotations in a layer, and zeros for a layer of other gates.
# On merged sums, only the sum of the derivatives of an orbit of rotations is correct, so each of them gets the mean.
function _meanderivatives(G::AbstractSiteSymmetry, layer, cache; thread::Bool)
    if !all(_isrotation, layer)
        return zeros(length(layer))
    end
    canonical = canonicalform(G, paulitype(cache))
    generator_masks, _ = _pstrsandangles(paulitype(cache), layer)
    # the same rotation can be there more than once
    unique_masks = unique(generator_masks)
    unique_orbits = canonical.(unique_masks)
    derivatives = [_lookupcommutatordot(canonical, gate_mask, cache; thread) for gate_mask in unique_masks]
    means = Dict(orbit => sum(derivatives[unique_orbits.==orbit]) / count(==(orbit), unique_orbits) for orbit in unique(unique_orbits))
    return [means[canonical(gate_mask)] for gate_mask in generator_masks]
end
