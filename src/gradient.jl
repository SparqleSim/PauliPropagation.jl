### gradient.jl
##
# Computes gradients of a Pauli propagation expectation value via backpropagation.
##
###


"""
    rewindgradient(circuit, psum::AbstractPauliSum, params, overlapfunc; thread=true, keep_rel_dual=0.03, backward_terms_factor=nothing, kwargs...)

Compute `overlapfunc(propagate(circuit, psum, params; kwargs...))` together with its gradient with
respect to `params`, in one paired forward and backward sweep costing O(length(circuit)) gate applications.
The only parametrized gates can be `PauliRotation`s and `GateLayer`s whose parametrized gates are `PauliRotation`s.
The gradient has the same shape as `params`, with a vector of derivatives for every `GateLayer`.
All other gates must not be parametrized or frozen via `freeze(gate, param)` before inputting to `rewindgradient`.
Noise channels are not supported, frozen or not, because the backward sweep cannot undo them.
`overlapfunc` must be linear in the coefficients of the Pauli sum it is handed, e.g. any of
`overlapwithzero`, `overlapwithplus`, `overlapwithcomputational`, `overlapwithmaxmixed`, or
`overlapwithpaulisum`.
`thread` does not reach `overlapfunc`: to turn off multithreading there as well, pass it to the overlap,
e.g. `psum -> overlapwithpaulisum(rho, psum; thread=false)`.
`kwargs` are passed on to `applymergetruncate!` in the forward sweep and the operator side of the
backward sweep.
The backward sweep keeps a Pauli string that `min_abs_coeff`, `min_rel_coeff` or `max_terms` would drop as long as the
derivative of the expectation by its coefficient is, in absolute value, at least `keep_rel_dual` times the largest such
derivative over the Pauli strings of the propagated operator.
With `keep_rel_dual=Inf`, the backward sweep truncates by the coefficients of the operator alone.
The backward sweep undoes the gates on the truncated operator, which can leave it with more Pauli strings than the
forward sweep ever held. `backward_terms_factor` gives the backward sweep a term budget of that multiple of the number
of Pauli strings the forward sweep ended with, e.g. `backward_terms_factor=1.2` for 20% more, applied like `max_terms`:
the Pauli strings that `keep_rel_dual` keeps are kept beyond the budget.
If `max_terms` is passed as well, the backward sweep keeps to the smaller of the two budgets.
The budget is off by default, and is not meant for circuits whose operator shrinks again before the end of the forward
sweep, since it is measured from where that sweep ends.
Returns `(expec, grad)`.

This design is adapted from the publication ``Backpropagating Pauli Propagation'' by Lin et al. (arXiv:2607.15184).
"""
function rewindgradient(circuit, psum::AbstractPauliSum, params, overlapfunc; kwargs...)
    return rewindgradient!(circuit, deepcopy(psum), params, overlapfunc; kwargs...)
end

"""
    rewindgradient!(circuit, psum::AbstractPauliSum, params, overlapfunc; kwargs...)
    rewindgradient!(circuit, prop_cache::AbstractPauliPropagationCache, params, overlapfunc; kwargs...)

In-place version of `rewindgradient`, which leaves the propagated operator in `psum` or `prop_cache`.
"""
function rewindgradient!(circuit, psum::AbstractPauliSum, params, overlapfunc; kwargs...)
    return rewindgradient!(circuit, PropagationCache(psum), params, overlapfunc; kwargs...)
end

function rewindgradient!(circuit, forward_cache::AbstractPauliPropagationCache, params, overlapfunc; thread::Bool=true,
    keep_rel_dual::Real=0.03, backward_terms_factor=nothing, customtruncfunc=nothing, kwargs...)
    # check that the only parameterized gates are PauliRotations and layers of them
    @assert all(_isdifferentiable, circuit) "All parameterized gates must be PauliRotations or GateLayers of them."
    @assert all(_isrewindable, circuit) "Noise channels are not supported because they cannot be undone."

    # forward sweep: ordinary Heisenberg propagation, exactly as in `propagate`.
    propagate!(circuit, forward_cache, params; thread, customtruncfunc, kwargs...)
    expec = overlapfunc(activesum(forward_cache))

    # the dual sum starts from the final operator, with overlapfunc applied to each of its Pauli strings individually,
    # and is carried beside the coefficients of the operator through the backward sweep
    cache = wrapdual(forward_cache, overlapfunc; thread)

    # backward sweep: undo gates in the circuit's own original order
    heisenberg = false
    undo_circuit, undo_params = _preparecircuit(circuit, params, heisenberg)
    state = _BackwardSweepState(cache, _zerogradient(undo_params), 0)

    # without a nonzero dual coefficient the gradient is zero
    max_abs_dual = mapreducecoeffs(coeff -> abs(coeff.dual), max, cache; thread)
    if iszero(max_abs_dual)
        return expec, state.grad
    end
    keep = _KeepAbsDual(keep_rel_dual * max_abs_dual, customtruncfunc)
    backward_kwargs = _backwardkwargs(length(forward_cache), backward_terms_factor; kwargs...)
    PropagationBase._propagate!(_undostep!, undo_circuit, state, undo_params; thread, customtruncfunc=keep, backward_kwargs...)

    return expec, state.grad
end

# The keywords of the backward sweep. With a `backward_terms_factor`, its term budget is that multiple of the number of
# Pauli strings the forward sweep ended with, or the `max_terms` of the forward sweep if that is smaller.
_backwardkwargs(n_terms, ::Nothing; kwargs...) = kwargs
function _backwardkwargs(n_terms, backward_terms_factor; max_terms=nothing, kwargs...)
    # a budget of at least one Pauli string, which `topkabscoeff` asks for
    budget = max(1, ceil(Int, backward_terms_factor * n_terms))
    return (; kwargs..., max_terms=isnothing(max_terms) ? budget : min(max_terms, budget))
end


# The backward sweep undoes a gate by re-applying its Schrödinger-picture form,
# which only recovers the operator if the gate is invertible.
_isrewindable(gate) = true
_isrewindable(gate::ParametrizedNoiseChannel) = false
_isrewindable(gate::FrozenGate) = _isrewindable(gate.gate)
_isrewindable(layer::GateLayer) = all(_isrewindable, layer.gates)

# the gates whose parameters the backward sweep differentiates by
_isdifferentiable(gate::StaticGate) = true
_isdifferentiable(gate::ParametrizedGate) = false
_isdifferentiable(gate::PauliRotation) = true
_isdifferentiable(layer::GateLayer) = all(_isdifferentiable, layer.gates)


# a zero for the gradient by every parameter: a number, or a vector for a layer with one angle per rotation
_zerogradient(params) = [zero(float(param)) for param in params]

# The custom truncation of the backward sweep, which holds the user's customtruncfunc for the coefficient of the
# operator. The truncation of coefficients that holds it keeps a Pauli string below its threshold, from `min_abs_coeff`,
# `min_rel_coeff` or `max_terms`, whose dual coefficient is at least `keep_abs_dual` in absolute value. `max_freq` and
# `max_sins` truncate no number, and the coefficients of the operator are numbers.
struct _KeepAbsDual{D<:Real,F}
    keep_abs_dual::D
    customtruncfunc::F
end

@inline function (truncation::CoefficientTruncation{<:Real,<:Real,<:Real,<:_KeepAbsDual})(pstr, coeff)
    keep = truncation.customtruncfunc
    return (truncatemincoeff(coeff, truncation.min_abs_coeff) && truncatemincoeff(coeff.dual, keep.keep_abs_dual)) ||
           (!isnothing(keep.customtruncfunc) && keep.customtruncfunc(pstr, coeff.coeff))
end

# The creation floor of a layer pass reads the coefficient of the operator alone, so it would skip Pauli strings whose
# dual keeps what they create.
PropagationBase._coefficientcutoff(::CoefficientTruncation{<:Real,<:Real,<:Real,<:_KeepAbsDual}) = 0.0


# State propagated through the backward sweep
# carries everything it needs to compute the gradient on the fly
mutable struct _BackwardSweepState{CT,GT}
    cache::CT
    grad::GT
    param_idx::Int
end

# the backward sweep is carried by this state instead of a cache, so the operator sum is what is
# counted and what keeps its zone workers up
PropagationBase._termcount(state::_BackwardSweepState) = length(state.cache)
PropagationBase._withworkers(f::F, state::_BackwardSweepState, thread::Bool) where {F} =
    PropagationBase._withworkers(f, state.cache, thread)

# Records the gradient component for PauliRotation
function _undostep!(gate::PauliRotation, state::_BackwardSweepState, theta; thread::Bool=true, kwargs...)
    gate_mask = symboltoint(paulitype(state.cache), gate.symbols, gate.qinds)

    state.param_idx += 1
    state.grad[state.param_idx] = _generatorcommutatordot(gate_mask, state.cache; thread)

    # the operator sum truncates normally, and the dual sum loses every Pauli string that it loses
    applymergetruncate!(gate, state.cache, theta; thread, kwargs...)

    return state
end

# just undoes the application of a StaticGate. No gradient recorded.
function _undostep!(gate::StaticGate, state::_BackwardSweepState; thread::Bool=true, kwargs...)
    applymergetruncate!(gate, state.cache; thread, kwargs...)
    return state
end

# a layer without parametrized gates is undone like a static gate
function _undostep!(layer::GateLayer, state::_BackwardSweepState; thread::Bool=true, kwargs...)
    applymergetruncate!(layer, state.cache; thread, kwargs...)
    return state
end

# Records the gradient of a GateLayer: the derivatives by the parameters of its rotations.
# A layer that `applymergetruncate!` applies as rotations class by class is undone in one pass, which adds up the
# gradients of its rotations, and any other layer has its gates undone one by one.
function _undostep!(layer::GateLayer, state::_BackwardSweepState, params; kwargs...)
    undo! = if _layerroute(layer, state.cache; kwargs...) === _applyrotationlayer!
        _undolayer!
    else
        _undogatesonebyone!
    end
    # past a barrier to inference, so that a layer compiles only the way it is undone
    rotation_grads = Base.inferencebarrier(undo!)(layer, state.cache, params; kwargs...)

    state.param_idx += 1
    state.grad[state.param_idx] = _layergradient(params, rotation_grads)
    return state
end

# Undoes the gates of the layer one by one, and returns the gradients of its parametrized gates.
function _undogatesonebyone!(layer::GateLayer, cache, params; kwargs...)
    gate_state = _BackwardSweepState(cache, zeros(countparameters(layer)), 0)
    function undogate!(gate, args...)
        _undostep!(gate, gate_state, args...; kwargs...)
        return
    end
    PropagationBase._foreachgate(undogate!, layer, params)
    return gate_state.grad
end

# the gradient of a layer from those of its parametrized rotations: a number for a number as its parameter
_layergradient(param::Number, rotation_grads) = only(rotation_grads)
_layergradient(params, rotation_grads) = rotation_grads


# The operator of `prop_cache` with its dual: every Pauli string keeps its coefficient and gets the overlap it has on its
# own as its coefficient in the dual sum. The dual coefficients are whatever `overlapfunc` returns for a single Pauli
# string -- real for every overlap the library ships. Nothing else in the backward sweep needs them complex: the dual is
# carried by the same real rotations as the operator, and the gradient pairs the two with the real signs of the rotations.
function wrapdual(prop_cache::AbstractPropagationCache, overlapfunc; thread::Bool=true)
    nq = nqubits(prop_cache)
    singletonoverlap(term) = overlapfunc(PauliString(nq, term, 1.0))

    dual_type = Base.promote_op(singletonoverlap, paulitype(prop_cache))
    if !isconcretetype(dual_type)
        dual_type = ComplexF64
    end
    coeff_type = _DualCoeff{coefftype(prop_cache),float(dual_type)}
    cache = PropagationCache(convertcoefftype(coeff_type, activesum(prop_cache)))
    withoverlap(term, coeff) = coeff_type(coeff.coeff, singletonoverlap(term))
    mapcoeffsbypair!(withoverlap, cache; thread)
    return cache
end

# The coefficient of a Pauli string in the operator sum and in the dual sum of the backward sweep. The gates act on both
# alike, and a truncation keeps or drops a Pauli string with both coefficients, so the dual sum keeps exactly the Pauli
# strings that the operator sum keeps.
struct _DualCoeff{CT,DT}
    coeff::CT
    dual::DT
end

Base.:*(coeff::_DualCoeff, factor::Number) = _DualCoeff(coeff.coeff * factor, coeff.dual * factor)
Base.:*(factor::Number, coeff::_DualCoeff) = coeff * factor
Base.:+(coeff1::_DualCoeff, coeff2::_DualCoeff) = _DualCoeff(coeff1.coeff + coeff2.coeff, coeff1.dual + coeff2.dual)
Base.zero(::Type{_DualCoeff{CO,CD}}) where {CO,CD} = _DualCoeff(zero(CO), zero(CD))

# a coefficient of the operator alone, without a dual
Base.convert(::Type{_DualCoeff{CO,CD}}, coeff::Number) where {CO,CD} = _DualCoeff{CO,CD}(coeff, zero(CD))

# the truncations read the coefficient of the operator
PropagationBase.truncatemincoeff(coeff::_DualCoeff, min_abs_coeff::Real) = truncatemincoeff(coeff.coeff, min_abs_coeff)
PropagationBase.tonumber(coeff::_DualCoeff) = coeff.coeff
PropagationBase.numcoefftype(::Type{_DualCoeff{CO,CD}}) where {CO,CD} = CO

# the classes of a layer of Pauli rotations are rotated with these coefficients as with numbers
PropagationBase._appliesinclasses(::Type{_DualCoeff{CO,CD}}) where {CO,CD} = CO <: Number && CD <: Number


# Gradient contribution for one gate: real((i/2) * dual_sum(commutator(generator, op_sum))).
# For a term that anticommutes with the generator, (i/2) times the commutator is its product with
# the generator, with the sign that the rotation gives that product (`paulirotationproduct`). So this
# is a single pass over the operator's terms, each adding its coefficient times the dual coefficient
# of its parent term, with that sign.
function _generatorcommutatordot(gate_mask, cache; thread::Bool=true)
    return _generatorcommutatordot(StorageType(cache), gate_mask, cache; thread)
end

# The general case: we go through the Pauli strings of the operator and skip those that commute with the generator.
# Every other one has a parent term, its product with the generator, and contributes its own coefficient times the
# dual coefficient of that parent, with the sign of the product. We find the parent by looking it up in the merged sum.
function _generatorcommutatordot(::StorageType, gate_mask, cache; thread::Bool=true)
    # a lookup needs the sum merged
    merge!(cache; thread)
    op_sum = activesum(cache)

    function commutatoroverlap(term, coeff)
        if commutes(term, gate_mask)
            return 0.0
        end
        parent_term, sign = paulirotationproduct(gate_mask, term)
        return real(sign * coeff.coeff * getmergedcoeff(op_sum, parent_term).dual)
    end

    return mapreduce(commutatoroverlap, +, cache; init=0.0, thread)
end

# On one sorted array: the real part of Σ_P s_P c_P d_P' over the Pauli strings P of the operator that anticommute
# with the generator, with P' the parent term of P (its product with the generator, of sign s_P), c the coefficients
# of the operator and d those of the dual. Terms that share their bits under the gate mask form a group, and XOR with
# the mask keeps their order, so each group finds its parents by walking the array forward from the last one found.
function _generatorcommutatordot(::PropagationBase.ArrayStorage, gate_mask, cache; thread::Bool=true)
    merge!(cache; thread)

    terms, coeffs = activeterms(cache), activecoeffs(cache)
    @assert length(terms) == length(coeffs) "the operator sum's terms and coefficients disagree in length"
    if isempty(terms)
        return 0.0
    end

    task_partitioner, n_tasks = PropagationBase._preparetasks(length(terms), thread)
    task_sums = Vector{Float64}(undef, n_tasks)

    function dot_chunk!(task_id)
        chunk = task_partitioner[task_id]
        task_sums[task_id] = _commutatordotrange(gate_mask, terms, coeffs, terms, coeffs, chunk.start, chunk.stop)
    end
    PropagationBase._eachtask(dot_chunk!, n_tasks)

    return sum(task_sums)
end

# A multi sum of arrays pairs each zone with the zone that holds the parents of its terms: the zone of a Pauli
# string is linear in it, so the generator's mask moves every term of a zone to the same zone.
function _generatorcommutatordot(::PropagationBase.MultiSumStorage{<:PropagationBase.ArrayStorage}, gate_mask, cache;
    thread::Bool=true)

    merge!(cache; thread)

    zone_caches = zonecaches(cache)
    parent_zone_offset = zoneof(zonemap(cache), gate_mask) - 1
    task_sums = Vector{Float64}(undef, length(zone_caches))

    function dot_zone!(zone_id)
        zone_cache = zone_caches[zone_id]
        parent_cache = zone_caches[((zone_id - 1) ⊻ parent_zone_offset) + 1]
        terms = activeterms(zone_cache)
        task_sums[zone_id] = _commutatordotrange(gate_mask, terms, activecoeffs(zone_cache),
            activeterms(parent_cache), activecoeffs(parent_cache), 1, length(terms))
    end
    PropagationBase._eachzone(dot_zone!, cache, thread)

    return sum(task_sums)
end

# how many groups one task keeps a search start for; a two-qubit rotation has at most eight
const _MAX_DOT_GROUPS = 16

function _commutatordotrange(gate_mask::TT, terms, coeffs, parent_terms, parent_coeffs, lo::Int, hi::Int) where {TT}
    total = 0.0
    if lo > hi
        return total
    end

    # everything the loop below reads unchecked, checked once here: the operator's chunk on both of
    # its arrays, and the coefficients of all the terms that the parents are searched among
    n_parents = length(parent_terms)
    checkbounds(terms, lo:hi)
    checkbounds(coeffs, lo:hi)
    checkbounds(parent_coeffs, 1:n_parents)

    group_gate_bits = Vector{TT}(undef, _MAX_DOT_GROUPS)  # the bits the terms of a group carry under the mask
    group_search_starts = fill(1, _MAX_DOT_GROUPS)        # where that group last found a parent
    n_groups = 0

    @inbounds for ii in lo:hi
        term = terms[ii]
        if commutes(term, gate_mask)
            continue
        end
        parent_term, sign = paulirotationproduct(gate_mask, term)

        gate_bits = term & gate_mask
        group_idx = 0
        for g in 1:n_groups
            if group_gate_bits[g] == gate_bits
                group_idx = g
                break
            end
        end
        if group_idx == 0 && n_groups < _MAX_DOT_GROUPS
            n_groups += 1
            group_idx = n_groups
            group_gate_bits[group_idx] = gate_bits
        end

        if group_idx == 0
            jj = searchsortedfirst(parent_terms, parent_term)
        else
            jj = _gallopingsearch(parent_terms, parent_term, group_search_starts[group_idx], n_parents)
            group_search_starts[group_idx] = jj
        end

        if jj <= n_parents && parent_terms[jj] == parent_term
            total += real(sign * coeffs[ii].coeff * parent_coeffs[jj].dual)
        end
    end

    return total
end

# The first index at or after `from` whose term is not smaller than `key`, found by doubling a window
# out from `from` and bisecting the last one. Called with a search start that only ever moves forward, this
# costs a handful of nearby reads instead of a binary search across the whole array.
@inline function _gallopingsearch(terms, key, from::Int, n::Int)
    # `n` is the length of `terms` and every index below stays in 1:n, so the reads are in bounds
    # whatever search start the caller hands in
    if from > n
        return n + 1
    end
    from = max(from, 1)
    @inbounds if terms[from] >= key
        return from
    end

    step = 1
    lo = from + 1
    hi = min(from + step, n)
    @inbounds while hi < n && terms[hi] < key
        lo = hi + 1
        step <<= 1
        hi = min(from + step, n)
    end
    if lo > hi
        return n + 1
    end

    return searchsortedfirst(terms, key, lo, hi, Base.Order.Forward)
end


### Undoing a layer of Pauli rotations class by class

# Undoes the rotations of a layer as `_applyrotationlayer!` applies them, on the operator that carries the dual beside
# its coefficients, and returns the gradient of every parametrized rotation: what the pairs of Pauli strings that a
# rotation mixes contribute, recorded by the rules the rotations are applied through and added up over the classes.
function _undolayer!(layer::GateLayer, cache, params; min_abs_coeff::Real=1e-10, max_weight::Real=Inf, max_freq::Real=Inf,
    max_sins::Real=Inf, min_rel_coeff=nothing, max_terms=nothing, customtruncfunc=nothing, thread::Bool=true, kwargs...)

    rotations, angles = _rotationsandangles(layer, params)
    rotation_grads = zeros(length(rotations))
    plan = _preparelayer(rotations, angles, cache)
    pass_min_abs_coeff = if isnothing(max_terms)
        min_abs_coeff
    else
        _budgetthreshold(plan, cache, max_terms; min_abs_coeff, max_weight, max_freq, max_sins, customtruncfunc, thread)
    end
    truncfunc = buildtruncfunc(cache;
        min_abs_coeff=pass_min_abs_coeff, max_weight, max_freq, max_sins, min_rel_coeff, customtruncfunc, thread)
    TT = paulitype(cache)
    CT = coefftype(cache)
    workspace = PropagationBase._takeworkspace(TT, CT, GradientScratch{TT,CT,eltype(plan.rules)})
    try
        _undopass!(cache, plan, truncfunc, workspace, rotation_grads; thread)
    finally
        PropagationBase._putbackworkspace!(workspace)
    end
    if !isnothing(max_terms)
        truncate!(cache; min_abs_coeff, max_terms, customtruncfunc, thread)
    end
    is_parametrized = [isparametrized(gate) for gate in layer.gates]
    return rotation_grads[is_parametrized]
end

# The rule of a rotation in a gradient pass: the rotation's rule, which also adds what every two Pauli strings it mixes
# contribute to the gradient of the rotation. Each of the two contributes its coefficient in the operator times the dual
# coefficient of the other, with the sign that the rotation gives the other, as every Pauli string does in
# `_generatorcommutatordot`; a partner that is absent contributes nothing, since its coefficients are zero.
struct _GradientRule{R}
    rule::R
    gradient::Vector{Float64}
    rotation::Int
end

@inline (gradient_rule::_GradientRule)(pstr, coeff) = @inline gradient_rule.rule(pstr, coeff)

PropagationBase._creationfloor(gradient_rule::_GradientRule, cutoff) = PropagationBase._creationfloor(gradient_rule.rule, cutoff)

@inline function PropagationBase.branchpair(gradient_rule::_GradientRule, pstr, coeff::_DualCoeff, partner, partner_coeff::_DualCoeff)
    new_coeff, new_partner_coeff, acts = PropagationBase.branchpair(gradient_rule.rule, pstr, coeff, partner, partner_coeff)
    if acts
        sign_to_partner = _partnersign(gradient_rule.rule, pstr)
        gradient_rule.gradient[gradient_rule.rotation] +=
            real(sign_to_partner * coeff.coeff * partner_coeff.dual) - real(sign_to_partner * partner_coeff.coeff * coeff.dual)
    end
    return new_coeff, new_partner_coeff, acts
end

# The scratch of a task of a gradient pass: the cache that the classes are loaded into, as in a layer pass, what the task
# adds to the gradient of every rotation of the layer, and the rules that record it there. They record through
# `branchpair`, which the branch of the hashed sum of the cache calls for every two Pauli strings it mixes.
struct GradientScratch{TT,CT,R}
    cache::PropagationBase.HashedPropagationCache{TT,CT}
    gradient::Vector{Float64}
    rules::Vector{_GradientRule{R}}
end

GradientScratch{TT,CT,R}() where {TT,CT,R} =
    GradientScratch{TT,CT,R}(PropagationCache(PropagationBase.HashedTermSum{TT,CT}(0)), Float64[], _GradientRule{R}[])

PropagationBase._rulesof(scratch::GradientScratch, plan::PropagationBase.LayerPlan) = scratch.rules

# One pass as `_applypass!` makes it, in which every task applies the rotations through rules of its own, which add up
# the gradients in its scratch, and those of all tasks are added to `rotation_grads` at the end.
function _undopass!(cache, plan, truncfunc::F, workspace, rotation_grads; thread::Bool=true) where {F}
    if length(cache) == 0
        return rotation_grads
    end
    sources = PropagationBase._passsources(StorageType(cache), cache, workspace, thread)
    n_tasks = length(sources)
    tasks = PropagationBase._ensurecount!(workspace.tasks, n_tasks)
    n_rotations = length(rotation_grads)
    for task_id in 1:n_tasks
        scratch = tasks[task_id].scratch
        fill!(resize!(scratch.gradient, n_rotations), 0.0)
        resize!(scratch.rules, n_rotations)
        for rotation in 1:n_rotations
            # the element type of the rules, not the type of this one: a layer whose rotations act on different numbers
            # of limbs has rules of several types, and a vector of abstract element type takes no narrower rule
            scratch.rules[rotation] = eltype(scratch.rules)(plan.rules[rotation], scratch.gradient, rotation)
        end
    end

    PropagationBase._applypass!(cache, plan, truncfunc, workspace, sources, thread)

    for task_id in 1:n_tasks
        rotation_grads .+= tasks[task_id].scratch.gradient
    end
    return rotation_grads
end
