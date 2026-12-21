### symmetrypropagate.jl
##
# Propagation with subgroup merging: `symmetrycircuit` cuts a circuit into commuting layers, checks them,
# and joins their plans into one circuit of frozen gates and `SymmetryMerge` gates, which `symmetrypropagate` propagates.
##
###


## Propagation

"""
    symmetrypropagate(G::AbstractSiteSymmetry, circuit, psum, thetas=nothing; kwargs...)
    symmetrypropagate!(G::AbstractSiteSymmetry, circuit, psum, thetas=nothing; kwargs...)

Propagate `psum`, a Pauli sum, a `PauliString` or a propagation cache, through `circuit` like `propagate`, and merge Pauli strings related by the symmetry group `G` as early as the circuit allows.
This is `propagate` of the circuit that `symmetrycircuit` returns for `G` and `circuit`.
Without truncation the result is the merge under `G` of what `propagate` returns, provided every layer and the state the result is contracted with are `G`-invariant.
As with any symmetry merge, the returned sum is to be contracted with `G`-invariant states only.
The sum is merged after gates only, so a circuit without gates returns it as it is.

The keywords `order`, `subgroups` and `check` are those of `symmetrycircuit`, `heisenberg` is as in `propagate`, and all others, e.g. `min_abs_coeff` or `thread`, are passed on to the gates.
With truncation the result differs from `propagate`, as for any reordering of the gates.
At a gate that is followed by a merge the coefficients are truncated after the merge, and the other gates truncate as in `propagate`.
`@countpaulis` holds two entries per merge, the sizes before and after it.
`max_freq` and `max_sins` wrap the coefficients as in `propagate`, while `symmetrypropagate!` does not wrap them, like `propagate!`, so wrap the coefficients first with `wrapcoefficients`.
`Performance.propagate(symmetrycircuit(G, circuit, thetas), psum)` applies the runs of Pauli rotations between merges as layers where that pays, e.g. with `subgroups=false`.

# Example
```julia
nq = 6
topology = [(i, j) for i in 1:nq for j in i+1:nq]
circuit = heisenbergtrottercircuit(nq, 4; topology)
thetas = fill(0.05, countparameters(circuit))
psum = PauliSum(nq)
for i in 1:nq
    add!(psum, :X, i)
end
merged = symmetrypropagate(PermutationSymmetry(nq), circuit, psum, thetas)
overlapwithplus(merged) ≈ overlapwithplus(propagate(circuit, psum, thetas))
>>> true
```
"""
function symmetrypropagate!(G::AbstractSiteSymmetry, circuit, thing, thetas=nothing;
    heisenberg::Bool=true, order=:auto, subgroups::Bool=true, check::Bool=true, kwargs...)
    _checknqubits(G, thing)
    plan = symmetrycircuit(G, circuit, thetas; heisenberg, order, subgroups, check)
    return propagate!(plan, thing; heisenberg, kwargs...)
end

function symmetrypropagate(G::AbstractSiteSymmetry, circuit, thing, thetas=nothing;
    heisenberg::Bool=true, order=:auto, subgroups::Bool=true, check::Bool=true, kwargs...)
    _checknqubits(G, thing)
    plan = symmetrycircuit(G, circuit, thetas; heisenberg, order, subgroups, check)
    if thing isa AbstractPauliPropagationCache
        # `propagate` has no out-of-place method for a cache
        return propagate!(plan, deepcopy(thing); heisenberg, kwargs...)
    else
        return propagate(plan, thing; heisenberg, kwargs...)
    end
end

@doc (@doc symmetrypropagate!) symmetrypropagate


## The plan of a circuit

"""
    symmetrycircuit(G::AbstractSiteSymmetry, circuit, thetas=nothing; heisenberg=true, order=:auto, subgroups=true, check=true)

Returns the circuit that `symmetrypropagate` propagates: the gates of `circuit` frozen with `thetas` and reordered inside their layers, with every gate after which the Pauli sum is merged wrapped into a `SymmetryMerge`.
The circuit is split into layers of mutually commuting Pauli rotations and layers of other gates.
Every gate goes into the earliest layer it commutes into, as decided by `commutes`, so that the gates of a circuit written qubit by qubit form `G`-invariant layers.
Inside a layer of rotations, T gates included, the sum is merged after every gate under the `stabilizer` of the gates applied so far, unless that is the trivial group, and under `G` after the last gate.
Other layers are applied whole and merged under `G` after their last gate.
`GateLayer`s in the circuit, e.g. from `PauliRotationLayer`, are kept as they are, and no gate is moved past them.
A circuit that already holds `SymmetryMerge` gates is refused.

The plan is built for the picture given by `heisenberg`, and with `heisenberg=true` it reads backwards, as the gates are applied from the back.
It must be propagated with the same `heisenberg` and without converting it by hand with `toheisenberg` or `toschrodinger`, otherwise `propagate` throws.
The plan is frozen and takes no parameters, since the merges depend on the angles.

The keyword arguments are:
- `order=:auto`: the order of the gates inside a rotation layer.
  `:given` keeps them as listed, `:lexicographic` sorts them by qubits and then Pauli symbols, with the sites of a class of a `PermutationSymmetry` next to each other, and `:orbits` applies them orbit by orbit of `G`.
  `:auto` is `:lexicographic` for a `PermutationSymmetry` and `:orbits` otherwise.
  A permutation of the positions in the layer applies to every rotation layer, which must all have that length, and with `heisenberg=true` it counts from the back of the layer.
  Without truncation the order changes how large the sum gets in between, never the result.
- `subgroups=true`: merge inside rotation layers.
  With `false` the sum is merged under `G` after every layer only, and the gates of a layer stay as listed unless `order` names another order.
- `check=true`: verify that every layer commutes and is `G`-invariant, angles included within `1e-10`.
  `check=false` skips this, for gates whose invariance cannot be verified, and then merges only where the circuit as written allows it.
  Its pieces are the runs of consecutive gates other than rotations and the layers of rotations found among consecutive rotations.
  The sum is merged after a layer only where every piece is applied completely or not at all, and inside a layer of rotations only if the layer consists of whole pieces.
  So gates that are invariant only together, like the three `CNOT`s of a `SWAP`, are never merged apart.
  Without truncation the result is exact if every piece or every layer is `G`-invariant.
  Otherwise it is wrong without an error, as for a ZZ rotation written as `CNOT`, `RZ`, `CNOT`, of which no piece is invariant.

# Example
```julia
nq = 8
bonds = [PauliRotation([:Z, :Z], [i, mod1(i + 1, nq)]) for i in 1:nq]
plan = symmetrycircuit(TranslationSymmetry(nq), bonds, fill(0.1, nq); heisenberg=false)
[gate.group for gate in plan if gate isa SymmetryMerge]
>>> 4-element Vector{PauliPropagation.AbstractSiteSymmetry}:
 SiteSymmetry(8, order 2)
 SiteSymmetry(8, order 4)
 SiteSymmetry(8, order 2)
 TranslationSymmetry(8)
```
"""
function symmetrycircuit(G::AbstractSiteSymmetry, circuit, thetas=nothing;
    heisenberg::Bool=true, order=:auto, subgroups::Bool=true, check::Bool=true)

    circuit, thetas = PropagationBase._promotecircandparams(circuit, thetas)
    _rejectmerges(circuit)
    PropagationBase._checknumberofparams(circuit, thetas)
    frozen = freeze(circuit, thetas)
    pieces = if check
        nothing
    else
        _writtenpieces(frozen, G)
    end
    if heisenberg
        frozen = toheisenberg(frozen)
        # a custom gate can convert to a merge or to a layer holding one
        _rejectmerges(frozen)
        # the pieces follow their gates
        if !isnothing(pieces)
            reverse!(first(pieces))
        end
    end
    plan = _plan(G, frozen, pieces; order, subgroups)
    if heisenberg
        plan = toheisenberg(plan)
    end
    # every merge records its picture, so that propagating the plan in the other one is refused
    return Gate[gate isa SymmetryMerge ? SymmetryMerge(gate.group, gate.gate, heisenberg) : gate for gate in plan]
end

# The plans of the layers of a circuit in the order they are applied, joined.
# With the check every layer is verified and merged inside and after; without it, only where no piece of the circuit as written is split.
function _plan(G::AbstractSiteSymmetry, circuit, pieces; order, subgroups::Bool)
    check = isnothing(pieces)
    layers = _layerpositions(circuit)
    whole = if check
        fill((true, true), length(layers))
    else
        _wholepieces(layers, pieces...)
    end
    TT = getinttype(nqubits(G))
    # identical rotation layers share a plan, gate objects included, since a frozen rotation is fixed by its Pauli string and angle
    plans = Dict{Tuple{Vector{TT},Vector{Float64},Bool,Bool},Vector{Gate}}()
    plan = Gate[]
    for (positions, (before, after)) in zip(layers, whole)
        gates = _layergates(circuit, positions)
        if isempty(gates)
            # a layer given in the circuit without gates
            continue
        elseif all(_isrotation, gates)
            pstrs, angles = _rotationdata(TT, gates)
            # merges inside the layer need it to consist of whole pieces
            inside = before && after
            key = (pstrs, angles, inside, after)
            if !haskey(plans, key)
                if check
                    _checkrotationlayer(G, gates, pstrs, angles)
                end
                plans[key] = _rotationlayerplan(G, gates, pstrs, angles; order, subgroups, inside, after)
            end
            append!(plan, plans[key])
        else
            if check
                _checkotherlayer(G, gates)
            end
            if after
                append!(plan, _wholelayerplan(G, gates))
            else
                append!(plan, gates)
            end
        end
    end
    return plan
end

# the plan of a layer of rotations, merged inside only with `subgroups` and if the layer consists of whole pieces
function _rotationlayerplan(G::AbstractSiteSymmetry, gates, pstrs, angles; order, subgroups::Bool, inside::Bool, after::Bool)
    if subgroups && inside
        return _rotationplan(G, gates, pstrs, angles, order)
    else
        # nothing is merged inside the layer, so `:auto` leaves the gates as listed
        ordered = if order === :auto
            gates
        else
            gates[_gateorder(G, gates, pstrs, order)]
        end
        if after
            return _wholelayerplan(G, ordered)
        else
            return ordered
        end
    end
end


## The layers of a circuit

# a layer given in the circuit, frozen with its parameters or not, and its gates, each frozen
_islayer(gate) = gate isa GateLayer || (gate isa FrozenGate && gate.gate isa GateLayer)
_frozengates(layer::GateLayer) = layer.gates
_frozengates(layer::FrozenGate{<:GateLayer}) = freeze(layer.gate.gates, layer.parameter)

_containsmerge(gate) = gate isa SymmetryMerge
_containsmerge(layer::GateLayer) = any(_containsmerge, layer.gates)
_containsmerge(frozen::FrozenGate) = _containsmerge(frozen.gate)

function _rejectmerges(circuit)
    if any(_containsmerge, circuit)
        throw(ArgumentError(
            "The circuit already holds `SymmetryMerge` gates; propagate it as it is."))
    end
    return nothing
end

# The layers of a frozen circuit, each as the positions of its entries: gates of one kind, Pauli rotations or other gates, that commute with each other.
# A gate joins the earliest layer of its kind that it reaches walking back over layers whose gates on its qubits all commute with it.
# The layers applied in order give the same operator as the circuit.
# A layer given in the circuit is a layer of its own, and no gate is moved past it.
function _layerpositions(circuit)
    layers = Vector{Int}[]
    # the layers since the last given layer, which a gate may still join, and for each the positions of its gates on each qubit
    runs = Vector{Int}[]
    runs_on_qubit = Dict{Int,Vector{Int}}[]
    for (position, gate) in enumerate(circuit)
        if _islayer(gate)
            append!(layers, runs)
            empty!(runs)
            empty!(runs_on_qubit)
            push!(layers, [position])
            continue
        end
        run = _joinedrun(gate, circuit, runs, runs_on_qubit)
        if run == 0
            push!(runs, Int[])
            push!(runs_on_qubit, Dict{Int,Vector{Int}}())
            run = length(runs)
        end
        push!(runs[run], position)
        for qind in qinds(gate)
            push!(get!(Vector{Int}, runs_on_qubit[run], qind), position)
        end
    end
    return append!(layers, runs)
end

# The layer that `gate` joins, or 0 if it starts a new one.
# This is the earliest layer of its kind that it reaches walking back over layers whose gates on its qubits all commute with it.
function _joinedrun(gate, circuit, runs, runs_on_qubit)
    joined = 0
    for run in reverse(eachindex(runs))
        for qind in qinds(gate)
            positions_on_qubit = get(runs_on_qubit[run], qind, ())
            if !all(position -> commutes(gate, circuit[position]), positions_on_qubit)
                return joined
            end
        end
        if _isrotation(gate) == _isrotation(circuit[first(runs[run])])
            joined = run
        end
    end
    return joined
end

# the gates at these positions of a frozen circuit, with a given layer replaced by its gates
function _layergates(circuit, positions)
    gates = Gate[]
    for position in positions
        entry = circuit[position]
        if _islayer(entry)
            append!(gates, _frozengates(entry))
        else
            push!(gates, entry)
        end
    end
    return gates
end

# the layers of a frozen circuit as their gates, where a given layer without gates is no layer
_commutinglayers(circuit) = filter!(!isempty, [_layergates(circuit, positions) for positions in _layerpositions(circuit)])


## Merging without the check

# Without the check the caller vouches for the pieces of the circuit as written: every run of consecutive gates other than rotations,
# and every layer of rotations found among consecutive rotations. The sum is merged only where no piece is split, so the gates still to come are whole pieces.

# The piece of every position of a frozen circuit, 0 for none, and the number of positions of every piece.
# A layer given in the circuit is a piece of its own if it holds only rotations, and counts as other gates if not.
# An empty layer belongs to no piece.
function _writtenpieces(circuit, G=nothing)
    piece = zeros(Int, length(circuit))
    sizes = Int[]
    # the positions of the consecutive entries of one kind gathered so far
    stretch = Int[]
    for (position, entry) in enumerate(circuit)
        gates = if _islayer(entry)
            _frozengates(entry)
        else
            nothing
        end
        if !isnothing(gates) && isempty(gates)
            continue
        elseif !isnothing(gates) && all(_isrotation, gates)
            _closestretch!(piece, sizes, stretch, circuit, G)
            push!(sizes, 1)
            piece[position] = length(sizes)
        else
            if !isempty(stretch) && _isrotation(entry) != _isrotation(circuit[first(stretch)])
                _closestretch!(piece, sizes, stretch, circuit, G)
            end
            push!(stretch, position)
        end
    end
    _closestretch!(piece, sizes, stretch, circuit, G)
    return piece, sizes
end

# the pieces of a stretch: the layers of a stretch of rotations, or all of a stretch of other gates
function _closestretch!(piece, sizes, stretch, circuit, G)
    if isempty(stretch)
        return nothing
    end
    rotations = _isrotation(circuit[first(stretch)])
    parts = if rotations
        _layerpositions(circuit[stretch])
    else
        [collect(eachindex(stretch))]
    end
    # A stretch skips the empty layers inside it, which stop reordering.
    # A layer of rotations across one is cut there only where the rotations on each side are invariant by themselves.
    if rotations && !isnothing(G) && last(stretch) - first(stretch) + 1 > length(stretch)
        sections = cumsum([1; diff(stretch) .> 1])
        parts = [fragment for part in parts for fragment in _splitrotationpiece(G, circuit, stretch, part, sections)]
    end
    for part in parts
        push!(sizes, length(part))
        piece[stretch[part]] .= length(sizes)
    end
    empty!(stretch)
    return nothing
end

# The whole piece is invariant by the caller's word.
# Since its rotations commute and are invertible, either side of an empty layer is invariant as soon as the other one is.
function _splitrotationpiece(G, circuit, stretch, part, sections)
    if sections[first(part)] == sections[last(part)]
        return [part]
    end
    prefix = diff(sections[part]) .!= 0
    suffix = copy(prefix)
    gates = circuit[stretch[part]]
    TT = getinttype(nqubits(G))
    keys = [(_paulistringof(TT, _rotationof(gate)), _angleof(gate)) for gate in gates]
    for perm in generators(G)
        shifts = _shiftsof(perm)
        images = [(_permutesites(pstr, shifts), angle) for (pstr, angle) in keys]
        _invariantprefixes!(prefix, keys, images)
        _invariantprefixes!(view(suffix, length(suffix):-1:1),
            view(keys, length(keys):-1:1), view(images, length(images):-1:1))
    end
    cuts = findall(prefix .| suffix)
    return [part[lo+1:hi] for (lo, hi) in zip([0; cuts], [cuts; length(part)])]
end

# Keeps a candidate cut after every prefix whose rotations the permutation maps onto themselves, exact strings and angles included.
# The balance counts every rotation of the prefix up and every image down, and it is empty exactly for an invariant prefix.
function _invariantprefixes!(cuts, keys, images)
    balance = Dict{eltype(keys),Int}()
    for i in eachindex(cuts)
        if !isequal(keys[i], images[i])
            for (key, delta) in ((keys[i], 1), (images[i], -1))
                count = get(balance, key, 0) + delta
                if count == 0
                    delete!(balance, key)
                else
                    balance[key] = count
                end
            end
        end
        cuts[i] &= isempty(balance)
    end
    return
end

# for every layer, in the order the layers are applied, whether no piece is split before it and after it
function _wholepieces(layers, piece, sizes)
    applied = zeros(Int, length(sizes))
    nsplit = 0
    whole = Tuple{Bool,Bool}[]
    for positions in layers
        before = nsplit == 0
        for position in positions
            index = piece[position]
            if index == 0
                continue
            end
            applied[index] += 1
            if applied[index] == 1
                nsplit += 1
            end
            if applied[index] == sizes[index]
                nsplit -= 1
            end
        end
        push!(whole, (before, nsplit == 0))
    end
    return whole
end


## The checks behind `check=true`

# A rotation layer must commute and be G-invariant for the merges inside and after it to be exact.
# `pstrs` and `angles` are the `_rotationdata` of `gates`, which the errors name.
function _checkrotationlayer(G::AbstractSiteSymmetry, gates, pstrs, angles)
    for ii in eachindex(pstrs), jj in ii+1:lastindex(pstrs)
        if !commutes(pstrs[ii], pstrs[jj])
            throw(ArgumentError(
                "The gates $(gates[ii]) and $(gates[jj]) of a layer given in the circuit do not commute, so they " *
                "do not form a layer. Build layers with `PauliRotationLayer`, which checks."))
        end
    end
    A = _angles(pstrs, angles)
    perm = _breakinggenerator(G, A)
    if isnothing(perm)
        return nothing
    end
    # the first gate that the permutation maps to no rotation of the layer with the same angle
    shifts = _shiftsof(perm)
    broken = findfirst(k -> !_hasrotation(A, _permutesites(pstrs[k], shifts), A[pstrs[k]]), eachindex(pstrs))
    throw(ArgumentError(
        "A layer of $(length(gates)) Pauli rotations is not invariant under $(G): $(_permutationtext(perm)) maps the gate " *
        "$(gates[broken]) to a rotation that the layer does not hold with that angle. Pass `check=false` to skip this test."))
end

# a site permutation in words: a swap by its two sites, any other by the images of the sites
function _permutationtext(perm)
    moved = findall(site -> perm[site] != site, eachindex(perm))
    if length(moved) == 2
        return "the swap of sites $(moved[1]) and $(moved[2])"
    else
        return "the site permutation $(perm)"
    end
end

# the qubits a gate acts on, in the order the gate lists them, or `nothing` if unknown
function _gatequbits(gate)
    if gate isa FrozenGate
        return _gatequbits(gate.gate)
    elseif hasproperty(gate, :qinds)
        return Tuple(gate.qinds)
    elseif hasproperty(gate, :qind)
        return (gate.qind,)
    else
        return nothing
    end
end

# Clifford gates that do not care about the order of their qubits, as the Schrödinger picture transposes them
const _SYMMETRIC_CLIFFORDS = (:CZ, :SWAP, :ZZpihalf, :CZ_transpose, :SWAP_transpose, :ZZpihalf_transpose)

# A gate as (type, qubits, other fields, parameter) with its qubits replaced by their images under `perm`.
# A Pauli rotation, T gates included, is keyed by its permuted Pauli string and its angle instead.
# Other fields are compared as they are, so gates that cache qubit-dependent data only match their own copies.
function _gatekey(gate, perm)
    if _isrotation(gate)
        return (PauliRotation, _permute(_paulistringof(getinttype(length(perm)), _rotationof(gate)), perm), _angleof(gate))
    end
    inner, param = if gate isa FrozenGate
        (gate.gate, gate.parameter)
    else
        (gate, nothing)
    end
    qubits = map(q -> perm[q], _gatequbits(gate))
    if inner isa CliffordGate && inner.symbol in _SYMMETRIC_CLIFFORDS
        qubits = Tuple(sort(collect(qubits)))
    end
    others = Tuple(getfield(inner, name) for name in fieldnames(typeof(inner)) if name ∉ (:qinds, :qind))
    return (typeof(inner), qubits, others, param)
end

# A layer of other gates is applied as given and merged afterwards.
# Its gates must commute, so that their order does not matter, and their multiset must be G-invariant.
function _checkotherlayer(G::AbstractSiteSymmetry, gates)
    nq = nqubits(G)
    for gate in gates
        if isnothing(_gatequbits(gate))
            throw(ArgumentError(
                "Cannot check whether a layer with a $(typeof(gate)) is invariant under the symmetry; pass `check=false`."))
        end
    end
    for ii in eachindex(gates), jj in ii+1:lastindex(gates)
        if !commutes(gates[ii], gates[jj])
            throw(ArgumentError(
                "The gates $(gates[ii]) and $(gates[jj]) of a layer do not commute, so the order of the gates matters and " *
                "the invariance of the layer cannot be verified. Pass `check=false` if the layer is known to be invariant under the symmetry."))
        end
    end
    identity_perm = collect(1:nq)
    counts = Dict{Any,Int}()
    for gate in gates
        key = _gatekey(gate, identity_perm)
        counts[key] = get(counts, key, 0) + 1
    end
    for perm in generators(G), gate in gates
        if get(counts, _gatekey(gate, perm), 0) != counts[_gatekey(gate, identity_perm)]
            throw(ArgumentError(
                "A layer is not invariant under $(G): $(_permutationtext(perm)) maps the gate $(gate) to a gate " *
                "that is missing or differs. Pass `check=false` to skip this test."))
        end
    end
    return nothing
end
