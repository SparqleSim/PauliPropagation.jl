### symmetrypropagate.jl
##
# Propagation with subgroup merging. `symmetrycircuit` cuts the circuit into layers of mutually
# commuting Pauli rotations and layers of other gates, verifies them, and joins the plans of the
# layers (subgroups.jl) into one circuit of frozen gates and `SymmetryMerge` gates (groups.jl),
# which `symmetrypropagate` hands to `propagate`.
##
###


## The layers of a circuit

# a layer given in the circuit, frozen with its parameters or not, and its gates, each frozen
_islayer(gate) = gate isa GateLayer || (gate isa FrozenGate && gate.gate isa GateLayer)
_frozengates(layer::GateLayer) = layer.gates                                     # a layer without parameters
_frozengates(layer::FrozenGate{<:GateLayer}) = freeze(layer.gate.gates, layer.parameter)

_containsmerge(gate) = gate isa SymmetryMerge
_containsmerge(layer::GateLayer) = any(_containsmerge, layer.gates)
_containsmerge(frozen::FrozenGate) = _containsmerge(frozen.gate)

function _rejectmerges(circuit)
    any(_containsmerge, circuit) && throw(ArgumentError(
        "The circuit already holds `SymmetryMerge` gates; propagate it as it is."))
    return
end

# The layers of a frozen circuit, each as the positions of its entries: gates that commute with
# each other and are of one kind, Pauli rotations or other gates. A gate joins the earliest layer
# of its kind that it reaches walking back over layers whose gates on its qubits all commute with
# it (`commutes`, Gates/gatelayers.jl), so that e.g. the RX, RZ, RX of a circuit written qubit by
# qubit form three layers over all qubits. The layers applied in order give the same operator as
# the circuit. A layer given in the circuit is a layer of its own, whatever its gates, and no
# gate is moved past it.
function _layerpositions(circuit)
    layers = Vector{Int}[]
    # the layers gathered since the last given layer, which a gate may still join, and for each
    # its positions on each qubit, so that a gate is only compared with the gates it shares a qubit with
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

# The layer that `gate` joins, or 0 if it starts a new one: the earliest of its kind, a Pauli
# rotation or not, that it reaches walking back over layers whose gates on its qubits all commute
# with it.
function _joinedrun(gate, circuit, runs, runs_on_qubit)
    joined = 0
    for run in reverse(eachindex(runs))
        for qind in qinds(gate)
            all(position -> commutes(gate, circuit[position]), get(runs_on_qubit[run], qind, ())) || return joined
        end
        if _isrotation(gate) == _isrotation(circuit[first(runs[run])])
            joined = run
        end
    end
    return joined
end

# the gates at these positions of a frozen circuit, a given layer replaced by its gates
_layergates(circuit, positions) =
    Gate[gate for position in positions for gate in (_islayer(circuit[position]) ? _frozengates(circuit[position]) : (circuit[position],))]

# the layers of a frozen circuit as their gates; a given layer without gates is no layer
_commutinglayers(circuit) = filter!(!isempty, [_layergates(circuit, positions) for positions in _layerpositions(circuit)])


## Merging without the check

# A merge is exact when the gates still to come are invariant. With the check that is verified
# layer by layer. Without it the caller vouches for the circuit, and can only do so for what the
# circuit shows, its pieces as written: every run of consecutive gates other than rotations, and
# every layer of rotations found among consecutive rotations. The layers are still found as with
# the check, which may take gates from several pieces. So the sum is merged only where every
# piece is applied completely or not at all: the gates still to come are then whole pieces, and
# the merge is exact if the pieces are invariant, and also if the layers are, as with the check.
# Skipping a merge preserves the untruncated result but may change later coefficient truncation.

# The piece of every position of a frozen circuit (0 for none) and the number of positions of
# every piece. A layer given in the circuit is a piece of its own if it holds only rotations and
# counts as other gates if not. An empty layer belongs to no piece.
function _writtenpieces(circuit, G=nothing)
    piece = zeros(Int, length(circuit))
    sizes = Int[]
    stretch = Int[]         # the positions of the consecutive entries of one kind gathered so far
    for (position, entry) in enumerate(circuit)
        gates = _islayer(entry) ? _frozengates(entry) : nothing
        gates !== nothing && isempty(gates) && continue
        if gates !== nothing && all(_isrotation, gates)
            _closestretch!(piece, sizes, stretch, circuit, G)
            push!(sizes, 1)
            piece[position] = length(sizes)
            continue
        end
        if !isempty(stretch) && _isrotation(entry) != _isrotation(circuit[first(stretch)])
            _closestretch!(piece, sizes, stretch, circuit, G)
        end
        push!(stretch, position)
    end
    _closestretch!(piece, sizes, stretch, circuit, G)
    return piece, sizes
end

# the pieces of a stretch: the layers of a stretch of rotations, or all of a stretch of other gates
function _closestretch!(piece, sizes, stretch, circuit, G)
    isempty(stretch) && return
    rotations = _isrotation(circuit[first(stretch)])
    parts = rotations ? _layerpositions(circuit[stretch]) : [collect(eachindex(stretch))]
    # The only omitted entries inside a stretch are empty layers. They stop reordering, but
    # the caller may be relying on the rotations on either side being invariant only together.
    if rotations && G !== nothing && last(stretch) - first(stretch) + 1 > length(stretch)
        sections = cumsum([1; diff(stretch) .> 1])
        parts = [fragment for part in parts for fragment in _splitrotationpiece(G, circuit, stretch, part, sections)]
    end
    for part in parts
        push!(sizes, length(part))
        piece[stretch[part]] .= length(sizes)
    end
    empty!(stretch)
    return
end

# The whole piece is invariant by the caller's assumption. Since its rotations commute and are
# invertible, proving either side of an empty layer invariant proves the other side invariant too.
function _splitrotationpiece(G, circuit, stretch, part, sections)
    sections[first(part)] == sections[last(part)] && return [part]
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

# Check every candidate prefix in one pass. The balance is the difference of the two multisets,
# keyed by the original frozen angles and strings. An empty balance certifies exact invariance.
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
            index == 0 && continue
            applied[index] += 1
            applied[index] == 1 && (nsplit += 1)
            applied[index] == sizes[index] && (nsplit -= 1)
        end
        push!(whole, (before, nsplit == 0))
    end
    return whole
end


## The checks behind `check=true`

# A rotation layer must commute and be G-invariant for the merges inside and after it to be
# exact. `pstrs` and `angles` are the `_rotationdata` of `gates`, which the errors name.
function _checkrotationlayer(G::AbstractSiteSymmetry, gates, pstrs, angles)
    for ii in eachindex(pstrs), jj in ii+1:lastindex(pstrs)
        commutes(pstrs[ii], pstrs[jj]) || throw(ArgumentError(
            "The gates $(gates[ii]) and $(gates[jj]) of a layer given in the circuit do not commute, so they " *
            "do not form a layer. Build layers with `PauliRotationLayer`, which checks."))
    end
    A = _angles(pstrs, angles)
    perm = _breakinggenerator(G, A)
    perm === nothing && return nothing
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
    length(moved) == 2 && return "the swap of sites $(moved[1]) and $(moved[2])"
    return "the site permutation $(perm)"
end

# the qubits a gate acts on, in the order the gate lists them, or `nothing` if unknown
function _gatequbits(gate)
    gate isa FrozenGate && return _gatequbits(gate.gate)
    hasproperty(gate, :qinds) && return Tuple(gate.qinds)
    hasproperty(gate, :qind) && return (gate.qind,)
    return nothing
end

# Clifford gates that do not care about the order of their qubits, as the Schrödinger picture transposes them
const _SYMMETRIC_CLIFFORDS = (:CZ, :SWAP, :ZZpihalf, :CZ_transpose, :SWAP_transpose, :ZZpihalf_transpose)

# A gate as (type, qubits, other fields, parameter) with its qubits replaced by their images under
# `perm`. A Pauli rotation, a T gate among them, is keyed by its permuted Pauli string and its
# angle instead. Other fields are compared as they are, so gates caching qubit-dependent data
# only match their own copies.
function _gatekey(gate, perm)
    if _isrotation(gate)
        return (PauliRotation, _permute(_paulistringof(getinttype(length(perm)), _rotationof(gate)), perm), _angleof(gate))
    end
    inner = gate isa FrozenGate ? gate.gate : gate
    param = gate isa FrozenGate ? gate.parameter : nothing
    qubits = map(q -> perm[q], _gatequbits(gate))
    inner isa CliffordGate && inner.symbol in _SYMMETRIC_CLIFFORDS && (qubits = Tuple(sort(collect(qubits))))
    others = Tuple(getfield(inner, name) for name in fieldnames(typeof(inner)) if name ∉ (:qinds, :qind))
    return (typeof(inner), qubits, others, param)
end

# A layer of other gates is applied as given and merged afterwards, so its gates must commute, so
# that their order does not matter, and their multiset must be G-invariant. `_commutinglayers`
# gathers only commuting gates; a layer given in the circuit is verified here.
function _checkotherlayer(G::AbstractSiteSymmetry, gates)
    nq = nqubits(G)
    for gate in gates
        _gatequbits(gate) === nothing && throw(ArgumentError(
            "Cannot check whether a layer with a $(typeof(gate)) is invariant under the symmetry; pass `check=false`."))
    end
    for ii in eachindex(gates), jj in ii+1:lastindex(gates)
        commutes(gates[ii], gates[jj]) || throw(ArgumentError(
            "The gates $(gates[ii]) and $(gates[jj]) of a layer do not commute, so the order of the gates matters and " *
            "the invariance of the layer cannot be verified. Pass `check=false` if the layer is known to be invariant under the symmetry."))
    end
    identity_perm = collect(1:nq)
    counts = Dict{Any,Int}()
    for gate in gates
        key = _gatekey(gate, identity_perm)
        counts[key] = get(counts, key, 0) + 1
    end
    for perm in generators(G), gate in gates
        get(counts, _gatekey(gate, perm), 0) == counts[_gatekey(gate, identity_perm)] || throw(ArgumentError(
            "A layer is not invariant under $(G): $(_permutationtext(perm)) maps the gate $(gate) to a gate " *
            "that is missing or differs. Pass `check=false` to skip this test."))
    end
    return nothing
end


## The plan of a circuit

"""
    symmetrycircuit(G::AbstractSiteSymmetry, circuit, thetas=nothing; heisenberg=true, order=:auto, subgroups=true, check=true)

The circuit that [`symmetrypropagate`](@ref) propagates: the gates of `circuit`, frozen with
`thetas` and reordered inside their layers, with every gate after which the Pauli sum is merged
wrapped into a [`SymmetryMerge`](@ref) under the subgroup of `G` that merge uses.

The circuit is split into layers of mutually commuting Pauli rotations and layers of other
gates. Every gate goes into the earliest layer it commutes into, as decided by
[`commutes`](@ref), so that e.g. the gates of a circuit written qubit by qubit form
`G`-invariant layers. Inside a layer of rotations (T gates among them, with their fixed angle) the gates are
applied in the order `order`, and after every gate
the sum is merged under the [`stabilizer`](@ref) of the gates applied so far, a subgroup of `G`
that maps them onto themselves, which is `G` again after the last gate. Other layers are applied
whole and merged under `G` after their last gate.

Like every circuit of the library, the plan is in the written order of the picture it is built
for and is to be propagated as it is with the same `heisenberg`. With the other one, or after
a conversion by hand with `toheisenberg` or `toschrodinger`, `propagate` throws, since the
merges would follow the wrong gates. With `heisenberg=true` (the default) the
gates are applied from the back, so the plan of a layer reads backwards; with `heisenberg=false`
it reads in the order the gates are applied.

# Keyword arguments
- `order=:auto`: the gate order inside a rotation layer: `:given` (as listed), `:lexicographic`
  (sorted by qubits, then Pauli symbols, where the sites of a class of a `PermutationSymmetry`
  count as neighbours whatever their indices), `:orbits` (orbit by orbit of `G`) or an explicit
  permutation of the positions in the layer, which then applies to every rotation layer, all of
  which must have that length; with `heisenberg=true` the positions count from the back of the
  layer as written, since the circuit is reversed first. Reordering is allowed because the
  gates commute; without truncation it changes how large the sum gets in between, never the
  result. `:auto` is `:lexicographic` for a [`PermutationSymmetry`](@ref), where the staircase
  order `(1,2), (1,3), ...` leaves products of symmetric groups on contiguous blocks of sites,
  and `:orbits` otherwise: the gates of one `G`-orbit are applied together, so that `G` survives
  whenever an orbit is complete, walking each orbit along the cycles of one group element in the
  order that makes the prefixes of a cycle invariant under that element's subgroups. For the 8
  bonds of a ring, listed in order and with `heisenberg=false`, this is `1, 5, 3, 7, 2, 6, 4, 8`,
  with `Z_2`, `Z_4`, `Z_2` and `Z_8` surviving. With `heisenberg=true` the walk starts at the
  last bond and the same groups survive.
- `subgroups=true`: merge inside rotation layers. `false` merges under `G` after every layer only,
  the plain symmetry merging, and keeps the gates of a layer as listed unless `order` names
  another order.
- `check=true`: verify that rotation layers commute and are `G`-invariant, angles included
  (two angles count as equal within `1e-10`), and that other gates commute and are invariant as
  a set. `check=false` skips these tests, for gates whose invariance cannot be verified. The
  layers are found as with the check, but the sum is merged only where the circuit as written
  allows it. Its pieces are the runs of consecutive gates other than rotations and the layers
  of rotations found among consecutive rotations. An empty supplied layer stops reordering.
  A commuting rotation piece spanning it may be split when the rotations on either side
  form a symmetry-invariant multiset, including their exact angles and multiplicities.
  A merge after a layer needs every piece to
  be applied completely or not at all, and the merges inside a layer of rotations need that
  layer to be made of whole pieces. Gates that are invariant only together, like the three
  `CNOT`s of a `SWAP`, are therefore never merged apart, and where the layers cut across the
  pieces a merge is left out. This can increase memory use and change which coefficients survive
  truncation. Without truncation the result is exact if
  every piece is `G`-invariant, or if every layer is, as with the check. You also assert that
  a layer given in the circuit commutes. If neither holds the result is wrong without an
  error: of a ZZ rotation written as `CNOT`, `RZ`, `CNOT`, for example, no piece is invariant.
  The plan shows every merge.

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

# Extended help
- To control the layering, put `GateLayer`s (e.g. [`PauliRotationLayer`](@ref)) into the
  circuit: they are kept as they are, and no gate is moved past them. A given layer mixing
  rotations with other gates is applied whole and checked as a set of whole gates.
- The plan is frozen: it takes no parameters, since the merges depend on the angles.
- A circuit that already holds `SymmetryMerge` gates, including inside nested layers, is refused;
  propagate it as it is.
"""
function symmetrycircuit(G::AbstractSiteSymmetry, circuit, thetas=nothing;
    heisenberg::Bool=true, order=:auto, subgroups::Bool=true, check::Bool=true)

    circuit, thetas = PropagationBase._promotecircandparams(circuit, thetas)
    _rejectmerges(circuit)
    PropagationBase._checknumberofparams(circuit, thetas)
    frozen = freeze(circuit, thetas)
    pieces = check ? nothing : _writtenpieces(frozen, G)
    if heisenberg
        frozen = toheisenberg(frozen)
        _rejectmerges(frozen)   # a custom gate can convert to a merge or a layer containing one
        # Piece membership belongs to the written circuit. Carry the IDs with their gates.
        isnothing(pieces) || reverse!(first(pieces))
    end
    plan = _plan(G, frozen, pieces; order, subgroups)
    heisenberg && (plan = toheisenberg(plan))
    # every merge remembers its picture, so that propagating the plan in the other one is refused
    return Gate[gate isa SymmetryMerge ? SymmetryMerge(gate.group, gate.gate, heisenberg) : gate for gate in plan]
end

# The plans of the layers of a circuit in propagation order, joined. With the check every layer is
# verified, so the sum is merged inside and after each; without it, only where no piece is split.
function _plan(G::AbstractSiteSymmetry, circuit, pieces; order, subgroups::Bool)
    check = isnothing(pieces)
    layers = _layerpositions(circuit)
    whole = check ? fill((true, true), length(layers)) : _wholepieces(layers, pieces...)
    TT = getinttype(nqubits(G))
    # identical layers share a plan, gate objects included: a frozen rotation is fixed by its Pauli
    # string and angle, so the first layer's gates serve every layer with the same strings and angles
    plans = Dict{Tuple{Vector{TT},Vector{Float64},Bool,Bool},Vector{Gate}}()
    plan = Gate[]
    for (positions, (before, after)) in zip(layers, whole)
        gates = _layergates(circuit, positions)
        isempty(gates) && continue          # a given layer without gates
        if all(_isrotation, gates)
            pstrs, angles = _rotationdata(TT, gates)
            inside = before && after        # the layer is then made of whole pieces
            append!(plan, get!(plans, (pstrs, angles, inside, after)) do
                check && _checkrotationlayer(G, gates, pstrs, angles)
                if subgroups && inside
                    _rotationplan(G, gates, pstrs, angles, order)
                else
                    # nothing is merged inside the layer, so `:auto` leaves the gates as listed
                    ordered = order === :auto ? gates : gates[_gateorder(G, gates, pstrs, order)]
                    after ? _wholelayerplan(G, ordered) : ordered
                end
            end)
        else
            check && _checkotherlayer(G, gates)
            append!(plan, after ? _wholelayerplan(G, gates) : gates)
        end
    end
    return plan
end


## Propagation

# the keywords of `symmetrypropagate`, and those that `propagate` and the gates of the library take
const _KNOWN_KEYWORDS = (:heisenberg, :order, :subgroups, :check,
    :min_abs_coeff, :max_weight, :max_freq, :max_sins, :min_rel_coeff, :customtruncfunc, :thread, :fused)

# Every other keyword is passed on to the gates, which ignore what they do not know, so that a
# misspelled keyword would do nothing without a word. A keyword that is nearly a known one is
# therefore refused. Anything else may be meant for a gate of the caller's own and passes.
function _checkkeywords(kwargs)
    for key in keys(kwargs)
        key in _KNOWN_KEYWORDS && continue
        for known in _KNOWN_KEYWORDS
            distance = _editdistance(string(key), string(known))
            if distance <= 1 || (distance == 2 && length(string(known)) >= 8)
                throw(ArgumentError("Unknown keyword `$(key)`; did you mean `$(known)`?"))
            end
        end
    end
    return nothing
end

# the number of edits that turn one word into the other: a character inserted, deleted or
# replaced, or two neighbouring characters swapped
function _editdistance(a::AbstractString, b::AbstractString)
    a, b = collect(a), collect(b)
    # the distances between a prefix of `a` and every prefix of `b`, for the last two prefixes of `a`
    before, row = Int[], collect(0:length(b))
    for i in eachindex(a)
        next = similar(row)
        next[1] = i
        for j in eachindex(b)
            next[j+1] = min(row[j+1] + 1, next[j] + 1, row[j] + (a[i] != b[j]))
            if i > 1 && j > 1 && a[i] == b[j-1] && a[i-1] == b[j]
                next[j+1] = min(next[j+1], before[j-1] + 1)
            end
        end
        before, row = row, next
    end
    return row[end]
end

"""
    symmetrypropagate(G::AbstractSiteSymmetry, circuit, psum, thetas=nothing; kwargs...)
    symmetrypropagate!(G::AbstractSiteSymmetry, circuit, psum, thetas=nothing; kwargs...)

Propagate `psum` (a Pauli sum, a `PauliString` or a propagation cache) through `circuit` like
[`propagate`](@ref), merging Pauli strings related by the symmetry group `G` as early as the
circuit allows: `propagate` of the [`symmetrycircuit`](@ref) of `G` and `circuit`.

Without truncation the result is the merge under `G` of what `propagate` returns, provided every
layer and the state the propagated sum is finally contracted with are `G`-invariant; `check=true`
verifies the layers. The sum is merged after gates only, so a circuit without gates returns it
as it is. As with any symmetry merge, the returned sum is to be contracted with
`G`-invariant states only.

The keywords `order`, `subgroups` and `check` are those of `symmetrycircuit`, `heisenberg` is as
in `propagate`, and all others, e.g. `min_abs_coeff` or `thread`, are passed on to the gates. A
keyword that is nearly one of these, e.g. `subgroup` or `chekc`, is refused as misspelled, since
the gates would ignore it: one edit away (a letter added, dropped or replaced, or two
neighbours swapped), or two edits for the names of eight or more letters.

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

# Extended help
- With truncation the result differs from `propagate`, as for any reordering of the gates. At a
  gate that is followed by a merge the coefficients are truncated after the merge; the other
  gates truncate as in `propagate`.
- `@countpaulis` holds two entries per merge, the sizes before and after it, so `@peakpaulis` is
  the size just before a merge where that is the largest.
- `max_freq` and `max_sins` wrap the coefficients as `propagate` does. `symmetrypropagate!`
  does not wrap them, like `propagate!`: on a sum with plain coefficients the two keywords do
  nothing, so wrap the coefficients first with `wrapcoefficients`.
- As with `propagate`, use a `VectorPauliSum` (or a cache built on one) for large simulations.
  `Performance.propagate(symmetrycircuit(G, circuit, thetas), psum)` applies the runs of Pauli
  rotations between merges as layers where that pays, e.g. the layers of `subgroups=false`.
"""
function symmetrypropagate!(G::AbstractSiteSymmetry, circuit, thing, thetas=nothing;
    heisenberg::Bool=true, order=:auto, subgroups::Bool=true, check::Bool=true, kwargs...)
    _checkkeywords(kwargs)
    _checknqubits(G, thing)
    plan = symmetrycircuit(G, circuit, thetas; heisenberg, order, subgroups, check)
    return propagate!(plan, thing; heisenberg, kwargs...)
end

function symmetrypropagate(G::AbstractSiteSymmetry, circuit, thing, thetas=nothing;
    heisenberg::Bool=true, order=:auto, subgroups::Bool=true, check::Bool=true, kwargs...)
    _checkkeywords(kwargs)
    _checknqubits(G, thing)
    plan = symmetrycircuit(G, circuit, thetas; heisenberg, order, subgroups, check)
    # `propagate` has no out-of-place method for a cache
    thing isa AbstractPauliPropagationCache && return propagate!(plan, deepcopy(thing); heisenberg, kwargs...)
    return propagate(plan, thing; heisenberg, kwargs...)
end

@doc (@doc symmetrypropagate!) symmetrypropagate
