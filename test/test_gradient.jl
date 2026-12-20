using Test
using Random

# Compares rewindgradient's expectation value and analytic gradient against a
# central-difference gradient computed via plain `propagate` on the same circuit.
# Uses min_abs_coeff=0.0 (exact, no truncation) since these circuits are small enough
# that the untruncated Pauli sum stays tiny, so any mismatch is due to the gradient
# and not truncation noise.
function _checkgradient(circuit, psum, params, overlapfunc; eps=1e-6, atol=1e-7)
    expec, grad = rewindgradient(circuit, deepcopy(psum), params, overlapfunc; min_abs_coeff=0.0)

    @test expec ≈ overlapfunc(propagate(circuit, deepcopy(psum), params; min_abs_coeff=0.0))
    @test length(grad) == length(params)
    # an all-zero gradient would match finite differences no matter what the code did
    @test any(!iszero, grad)

    fd_grad = zeros(length(params))
    for k in eachindex(params)
        plus_params = copy(params)
        plus_params[k] += eps
        minus_params = copy(params)
        minus_params[k] -= eps

        fplus = overlapfunc(propagate(circuit, deepcopy(psum), plus_params; min_abs_coeff=0.0))
        fminus = overlapfunc(propagate(circuit, deepcopy(psum), minus_params; min_abs_coeff=0.0))

        fd_grad[k] = (fplus - fminus) / (2eps)
    end

    @test grad ≈ fd_grad atol = atol
end


@testset "Test rewindgradient against finite differences" begin

    @testset "Pure PauliRotation circuit" begin
        nq = 4
        circuit = [
            PauliRotation(:X, 1),
            PauliRotation(:Y, 2),
            PauliRotation([:X, :Z], [1, 3]),
            PauliRotation(:Z, 4),
            PauliRotation([:Y, :Y], [2, 4]),
        ]
        params = [0.3, -0.7, 1.1, 0.42, -0.15]
        psum = VectorPauliSum(PauliString(nq, [:Z, :Z], [1, 3]))

        _checkgradient(circuit, psum, params, overlapwithzero)
    end

    @testset "Circuit with interspersed Clifford gates" begin
        nq = 4
        circuit = [
            PauliRotation(:X, 1),
            CliffordGate(:H, [2]),
            PauliRotation([:Y, :Z], [1, 3]),
            CliffordGate(:CNOT, [2, 3]),
            PauliRotation(:Z, 4),
            CliffordGate(:S, [4]),
            PauliRotation([:X, :X], [1, 4]),
        ]
        params = [0.2, -0.5, 0.83, -1.0]
        psum = VectorPauliSum(PauliString(nq, [:Z, :Z], [1, 4]))

        _checkgradient(circuit, psum, params, overlapwithzero)
    end

    @testset "Circuit with frozen parametrized gates" begin
        nq = 4
        circuit = [
            PauliRotation(:X, 1),
            PauliRotation(:Y, 2, 0.66),  # frozen, excluded from params/grad
            PauliRotation([:X, :Z], [1, 3]),
            PauliRotation(:Z, 4, -0.31),  # frozen
            PauliRotation([:Y, :Y], [2, 4]),
        ]
        params = [0.44, -0.9, 0.12]
        psum = VectorPauliSum(PauliString(nq, [:Z, :Z], [1, 3]))

        _checkgradient(circuit, psum, params, overlapwithzero)
    end

    @testset "Circuit with Clifford and frozen gates mixed together" begin
        nq = 5
        circuit = [
            PauliRotation(:X, 1),
            CliffordGate(:H, [2]),
            PauliRotation(:Y, 2, 0.5),  # frozen
            CliffordGate(:CZ, [2, 3]),
            PauliRotation([:X, :Z], [1, 3]),
            CliffordGate(:SX, [4]),
            PauliRotation(:Z, 4, -0.2),  # frozen
            PauliRotation([:Y, :X], [3, 5]),
            CliffordGate(:CNOT, [4, 5]),
            PauliRotation(:X, 5),
        ]
        params = [0.31, -0.62, 0.9, -0.44]
        psum = VectorPauliSum(PauliString(nq, [:Z], [3]))

        _checkgradient(circuit, psum, params, overlapwithzero)
    end

    @testset "Different overlap functions" begin
        nq = 4
        circuit = [
            PauliRotation(:X, 1),
            CliffordGate(:H, [2]),
            PauliRotation([:Y, :Z], [1, 3]),
            PauliRotation(:Z, 4, 0.27),  # frozen
            CliffordGate(:CNOT, [3, 4]),
            PauliRotation([:X, :X], [2, 4]),
        ]
        params = [0.18, -0.71, 0.53]
        psum = VectorPauliSum(PauliString(nq, [:Z, :Z], [1, 3]))

        for overlapfunc in (overlapwithzero, overlapwithplus)
            _checkgradient(circuit, psum, params, overlapfunc)
        end

        # unitary propagation conserves the trace, so the maximally mixed overlap is constant
        _, maxmixed_grad = rewindgradient(circuit, deepcopy(psum), params, overlapwithmaxmixed; min_abs_coeff=0.0)
        @test all(iszero, maxmixed_grad)

        # overlapwithcomputational needs the extra `onebitinds` argument, so wrap it
        # into the single-argument form that rewindgradient expects.
        onebitinds = [1, 3]
        computational_overlap(pobj) = overlapwithcomputational(pobj, onebitinds)
        _checkgradient(circuit, psum, params, computational_overlap)
    end

    @testset "Initial observable with multiple Pauli terms" begin
        nq = 4
        circuit = [
            PauliRotation(:X, 1),
            CliffordGate(:H, [2]),
            PauliRotation([:Y, :Z], [1, 3]),
            PauliRotation(:Z, 4, -0.4),  # frozen
            CliffordGate(:CNOT, [3, 4]),
            PauliRotation([:X, :X], [2, 4]),
        ]
        params = [0.37, -0.28, 0.61]

        obs = PauliSum(nq)
        add!(obs, [:Z, :Z], [1, 4], 0.6)
        add!(obs, [:X, :Y], [2, 3], -0.3)
        psum = VectorPauliSum(obs)

        _checkgradient(circuit, psum, params, overlapwithzero)
    end

    @testset "Equivalent results for PauliSum and PropagationCache inputs" begin
        nq = 4
        circuit = [
            PauliRotation(:X, 1),
            CliffordGate(:H, [2]),
            PauliRotation([:Y, :Z], [1, 3]),
            PauliRotation(:Z, 4, -0.31),  # frozen
            PauliRotation([:X, :X], [1, 4]),
        ]
        params = [0.44, -0.9, 0.12]

        dict_psum = PauliSum(nq)
        add!(dict_psum, [:Z, :X], [2, 3], 0.6)
        add!(dict_psum, [:X, :Y], [1, 4], -0.3)
        vec_psum = VectorPauliSum(dict_psum)

        expec_vec, grad_vec = rewindgradient(circuit, vec_psum, params, overlapwithzero; min_abs_coeff=0.0)
        expec_dict, grad_dict = rewindgradient(circuit, dict_psum, params, overlapwithzero; min_abs_coeff=0.0)
        cache = PropagationCache(deepcopy(vec_psum))
        expec_cache, grad_cache = rewindgradient!(circuit, cache, params, overlapwithzero; min_abs_coeff=0.0)

        @test expec_dict ≈ expec_vec
        @test grad_dict ≈ grad_vec
        @test expec_cache ≈ expec_vec
        @test grad_cache ≈ grad_vec

        # a multi sum runs both sweeps zone by zone, with either kind of zone
        for msum in (MultiPauliSum(dict_psum, 4), MultiPauliSum(vec_psum, 4))
            expec_multi, grad_multi = rewindgradient(circuit, msum, params, overlapwithzero; min_abs_coeff=0.0)
            @test expec_multi ≈ expec_vec
            @test grad_multi ≈ grad_vec
        end

        # the non-mutating entry point must leave the caller's Pauli sums untouched
        @test vec_psum == VectorPauliSum(dict_psum)
    end

    @testset "Circuit whose first gates commute with the final operator" begin
        # regression: H(4) leaves an array cache unsorted and RZ(1), touching nothing, does not merge it
        nq = 4
        obs = PauliString(nq, [:Z, :Z], [2, 3])
        circuit = [
            PauliRotation(:Z, 1),
            CliffordGate(:H, [4]),
            PauliRotation(:X, 2),
            PauliRotation(:Y, 3),
            PauliRotation(:Y, 4),
            PauliRotation([:X, :X], [3, 4]),
        ]
        params = [0.3, -0.7, 1.1, 0.42, -0.15]

        # a dense state gives every Pauli string weight, so a dropped dual term shows in the gradient
        rng = MersenneTwister(3)
        rho = PauliSum(nq, Dict{UInt8,Float64}(UInt8(i) => randn(rng) for i in 0:255))
        dense_overlap(pobj) = overlapwithpaulisum(rho, pobj)

        for psum in (PauliSum(obs), VectorPauliSum(obs), MultiPauliSum(VectorPauliSum(obs), 2), MultiPauliSum(PauliSum(obs), 2))
            _checkgradient(circuit, psum, params, dense_overlap)
        end
    end

    @testset "Truncation to empty sum does not error" begin
        # regression: min_abs_coeff truncating everything mid-sweep emptied the
        # caches and lastactiveindex threw a BoundsError on the empty view
        nq = 2
        circuit = [PauliRotation(:X, 1), PauliRotation(:Z, 2), PauliRotation(:Y, 1)]
        psum = VectorPauliSum(PauliSum(nq, PauliString(nq, :Z, 1)))
        params = [0.3, 0.7, 0.2]

        expec, grad = rewindgradient(circuit, psum, params, overlapwithzero; min_abs_coeff=10.0)
        @test iszero(expec)
        @test all(iszero, grad)
    end

    @testset "Noise channels are rejected" begin
        nq = 3
        params = [0.3, 0.4]
        psum = VectorPauliSum(PauliString(nq, [:Z, :Z], [1, 2]))

        for noise in (DepolarizingNoise(2), freeze(DepolarizingNoise(2), 0.1))
            circuit = Gate[PauliRotation(:X, 1), noise, PauliRotation(:Y, 2)]
            @test_throws AssertionError rewindgradient(circuit, psum, params, overlapwithzero)
        end
    end

    @testset "Random small circuits" begin
        Random.seed!(33)

        nq = 5
        one_qubit_symbols = (:X, :Y, :Z)
        clifford_symbols_1q = (:H, :S, :SX)

        for trial in 1:6
            circuit = Gate[]
            for _ in 1:8
                if rand() < 0.3
                    # single-qubit Clifford gate
                    push!(circuit, CliffordGate(rand(clifford_symbols_1q), [rand(1:nq)]))
                elseif rand() < 0.25
                    # two-qubit Clifford gate
                    q1, q2 = randperm(nq)[1:2]
                    push!(circuit, CliffordGate(rand((:CNOT, :CZ)), [q1, q2]))
                elseif rand() < 0.3
                    # frozen (fixed-parameter) Pauli rotation, excluded from params/grad
                    if rand() < 0.5
                        push!(circuit, PauliRotation(rand(one_qubit_symbols), rand(1:nq), randn()))
                    else
                        q1, q2 = randperm(nq)[1:2]
                        push!(circuit, PauliRotation(rand(one_qubit_symbols, 2), [q1, q2], randn()))
                    end
                else
                    # ordinary (differentiated) Pauli rotation
                    if rand() < 0.5
                        push!(circuit, PauliRotation(rand(one_qubit_symbols), rand(1:nq)))
                    else
                        q1, q2 = randperm(nq)[1:2]
                        push!(circuit, PauliRotation(rand(one_qubit_symbols, 2), [q1, q2]))
                    end
                end
            end

            n_params = countparameters(circuit)
            params = randn(n_params)
            pstr = PauliString(nq, [:Z, :Z], randperm(nq)[1:2])
            psum = VectorPauliSum(pstr)

            _checkgradient(circuit, psum, params, overlapwithzero)
        end
    end

    @testset "Truncations read the coefficient of the operator" begin
        nq = 4
        circuit = Gate[]
        for _ in 1:3
            append!(circuit, [PauliRotation(:X, q) for q in 1:nq])
            append!(circuit, [PauliRotation([:Z, :Z], [q, q + 1]) for q in 1:nq-1])
            push!(circuit, PauliRotation(:Y, 2))
            push!(circuit, CliffordGate(:H, [3]))
        end
        params = [0.2 + 0.1 * k for k in 1:countparameters(circuit)]

        # a custom truncation that drops what min_abs_coeff drops gives the same gradient, in both sweeps, when the
        # backward sweep keeps no Pauli string for its dual
        below_threshold(pstr, coeff::Float64) = abs(coeff) < 1e-3
        for psum in (VectorPauliSum(PauliString(nq, :Z, 2)), PauliSum(PauliString(nq, :Z, 2)))
            expec, grad = rewindgradient(circuit, psum, params, overlapwithzero; min_abs_coeff=0.0, customtruncfunc=below_threshold,
                keep_rel_dual=Inf)
            ref_expec, ref_grad = rewindgradient(circuit, psum, params, overlapwithzero; min_abs_coeff=1e-3, keep_rel_dual=Inf)
            untruncated_grad = rewindgradient(circuit, psum, params, overlapwithzero; min_abs_coeff=0.0)[2]
            @test expec == ref_expec
            @test grad == ref_grad
            @test grad != untruncated_grad

            # a relative threshold is taken from the coefficients of the operator
            rel_grad = rewindgradient(circuit, psum, params, overlapwithzero; min_abs_coeff=0.0, min_rel_coeff=1e-14)[2]
            @test rel_grad ≈ untruncated_grad
        end
    end

    @testset "keep_rel_dual keeps Pauli strings with a large dual" begin
        # A backward sweep after the same forward sweep, truncated by `backward_truncation` on the coefficients of the
        # operator alone. With keep_rel_dual = Inf, rewindgradient truncates as it does, and with keep_rel_dual = 0, it
        # drops nothing that the coefficients would, as one that truncates nothing.
        function plainbackwardgradient(circuit, psum, params, backward_truncation; truncation...)
            cache = PropagationCache(deepcopy(psum))
            propagate!(circuit, cache, params; truncation...)
            dual_cache = PP.wrapdual(cache, overlapwithzero)
            undo_circuit, undo_params = PP._preparecircuit(circuit, params, false)
            state = PP._BackwardSweepState(dual_cache, PP._zerogradient(undo_params), 0)
            PB._propagate!(PP._undostep!, undo_circuit, state, undo_params; backward_truncation...)
            return state.grad
        end

        # Inf keeps nothing for its dual, 0 keeps everything, and the default keeps some of what the coefficients drop
        function checkkeepreldual(circuit, psum, params; truncation...)
            expec, kept = rewindgradient(circuit, psum, params, overlapwithzero; truncation...)
            none_expec, none_kept = rewindgradient(circuit, psum, params, overlapwithzero; truncation..., keep_rel_dual=Inf)
            all_expec, all_kept = rewindgradient(circuit, psum, params, overlapwithzero; truncation..., keep_rel_dual=0.0)
            plain = plainbackwardgradient(circuit, psum, params, truncation; truncation...)
            reference = plainbackwardgradient(circuit, psum, params, (; min_abs_coeff=0.0); truncation...)
            kept, none_kept, all_kept, plain, reference =
                (reduce(vcat, grad) for grad in (kept, none_kept, all_kept, plain, reference))

            # the forward sweep does not see keep_rel_dual
            @test expec == none_expec == all_expec
            @test none_kept ≈ plain rtol = 1e-12
            @test all_kept ≈ reference rtol = 1e-12
            @test !isapprox(plain, reference; rtol=1e-6)
            @test !isapprox(kept, plain; rtol=1e-6)

            # the threshold is relative to the duals, so an overlap four times as large keeps the same Pauli strings
            scaled = rewindgradient(circuit, psum, params, pobj -> 4 * overlapwithzero(pobj); truncation...)[2]
            @test reduce(vcat, scaled) ≈ 4 .* kept rtol = 1e-12
        end

        nq = 4
        circuit = Gate[]
        for _ in 1:3
            append!(circuit, [PauliRotation(:X, q) for q in 1:nq])
            append!(circuit, [PauliRotation([:Z, :Z], [q, q + 1]) for q in 1:nq-1])
            push!(circuit, PauliRotation(:Y, 2))
            push!(circuit, CliffordGate(:H, [3]))
        end
        params = [0.2 + 0.1 * k for k in 1:countparameters(circuit)]
        for psum in (VectorPauliSum(PauliString(nq, :Z, 2)), PauliSum(PauliString(nq, :Z, 2)))
            checkkeepreldual(circuit, psum, params; min_abs_coeff=1e-3)
            # a relative threshold is resolved before every gate, and the dual keeps Pauli strings below it too
            checkkeepreldual(circuit, psum, params; min_abs_coeff=0.0, min_rel_coeff=1e-3)
        end

        # layers of rotations undone class by class, and a Clifford gate between them; every Pauli string on the first four
        # qubits fills classes enough that a layer pass reaches its creation floor
        nq = 8
        odd_bonds = [(i, i + 1) for i in 1:2:nq-1]
        even_bonds = [(i, i % nq + 1) for i in 2:2:nq]
        layers = Gate[]
        for _ in 1:2
            append!(layers, [PauliRotationLayer(:X, 1:nq), PauliRotationLayer([:Z, :Z], odd_bonds), CliffordGate(:H, [3]),
                PauliRotationLayer([:Z, :Z], even_bonds)])
        end
        layer_params = [fill(0.25 + 0.05 * k, length(layer.gates)) for (k, layer) in enumerate(layers) if layer isa GateLayer]
        dense_obs = PauliSum(nq)
        for code in 0:255
            symbols = [(:I, :X, :Y, :Z)[((code >> (2 * (q - 1))) & 3) + 1] for q in 1:4]
            add!(dense_obs, symbols, 1:4, 0.6^count(!=(:I), symbols) * (1 + 0.1 * (code % 7)))
        end
        checkkeepreldual(layers, VectorPauliSum(dense_obs), layer_params; min_abs_coeff=1e-2)
    end

    @testset "Circuits with rotation layers" begin
        nq = 6
        circuit = Gate[
            PauliRotationLayer(:X, 1:nq),
            # rotations on three qubits
            PauliRotationLayer([PauliRotation([:Z, :Z, :Z], [1, 2, 3]), PauliRotation([:Y, :X, :Y], [4, 5, 6]), PauliRotation([:X, :X], [1, 2])]),
            CliffordGate(:H, [3]),
            PauliRotationLayer([:Z, :Z], staircasetopology(nq)),
            PauliRotation(:X, 4),
            PauliRotationLayer([:X, :Y], [(1, 2), (4, 5)]),
            freeze(PauliRotationLayer(:Z, 1:nq), fill(0.35, nq)),
            PauliRotationLayer(:Y, nq:-1:1),
            # swapped pairs, which act on their qubits with two different Paulis
            PauliRotationLayer([:X, :Z], [(1, 2), (2, 1), (4, 5), (5, 4)]),
            # a generator of its own for every rotation, and a frozen rotation
            GateLayer([PauliRotation(:X, 1), PauliRotation([:Z, :Y], [2, 3]), PauliRotation(:Y, 4, 0.2), PauliRotation([:X, :X], [5, 6])]),
        ]
        # one angle per rotation, and none for the frozen layer and the frozen rotation
        params = Any[fill(0.3, nq), [0.2, -0.3, 0.25], [0.1 * i for i in 1:nq-1], -0.4, [0.5, -0.2], fill(0.25, nq), [0.3, -0.2, 0.15, 0.4],
            [0.35, -0.15, 0.45]]

        # A dense state gives every Pauli string an overlap, and Z on every qubit puts every rotation in the light cone, so
        # that no gradient entry is zero.
        rng = MersenneTwister(5)
        rho = PauliSum(nq, Dict{UInt16,Float64}(UInt16(i) => randn(rng) for i in 0:4^nq-1))
        dense_overlap(pobj) = overlapwithpaulisum(rho, pobj)
        obs = PauliSum(nq)
        for q in 1:nq
            add!(obs, :Z, q, 1.0)
        end

        function overlapat(params)
            return dense_overlap(propagate(circuit, obs, params; min_abs_coeff=0.0))
        end

        # central differences by every angle, those of a layer with one angle per rotation as a vector
        eps = 1e-6
        fd_grad = Any[]
        for k in eachindex(params)
            angles = params[k] isa Number ? [params[k]] : params[k]
            derivatives = zeros(length(angles))
            for index in eachindex(angles)
                plus_params = deepcopy(params)
                minus_params = deepcopy(params)
                if params[k] isa Number
                    plus_params[k] += eps
                    minus_params[k] -= eps
                else
                    plus_params[k][index] += eps
                    minus_params[k][index] -= eps
                end
                derivatives[index] = (overlapat(plus_params) - overlapat(minus_params)) / (2eps)
            end
            push!(fd_grad, params[k] isa Number ? only(derivatives) : derivatives)
        end
        @test all(entry -> all(!iszero, entry), fd_grad)

        # on a vector sum, as the other kinds of sum are checked against the rotations one by one below
        expec, grad = rewindgradient(circuit, VectorPauliSum(obs), params, dense_overlap; min_abs_coeff=0.0)
        @test expec ≈ overlapat(params)
        @test length(grad) == length(params)
        @test all(isapprox(entry, fd_entry; rtol=1e-6) for (entry, fd_entry) in zip(grad, fd_grad))
    end

    @testset "Rotation layers truncate as their rotations one by one" begin
        # a layer undoes its rotations as they are undone one by one, so the gradients agree up to the order of the sums
        nq = 8
        # the bonds of a ring in two layers, so that no two rotations of a layer act on one qubit
        odd_bonds = [(i, i + 1) for i in 1:2:nq-1]
        even_bonds = [(i, i % nq + 1) for i in 2:2:nq]
        layers = Gate[]
        rotations = Gate[]
        for _ in 1:2
            for (symbols, qinds) in ((:X, 1:nq), (:Z, 1:nq), ([:Z, :Z], odd_bonds), ([:Z, :Z], even_bonds))
                push!(layers, PauliRotationLayer(symbols, qinds))
                append!(rotations, [PauliRotation(symbols, collect(rotation_qinds)) for rotation_qinds in qinds])
            end
        end
        layer_params = [fill(0.2 + 0.05 * k, length(layer.gates)) for (k, layer) in enumerate(layers)]
        rotation_params = reduce(vcat, layer_params)

        # a custom truncation reads the coefficient of the operator, and min_rel_coeff undoes the rotations of a layer one by one
        below_threshold(pstr, coeff::Float64) = abs(coeff) < 1e-4
        truncations = ((; min_abs_coeff=1e-4), (; min_abs_coeff=1e-6, max_weight=4.0),
            (; min_abs_coeff=0.0, customtruncfunc=below_threshold), (; min_abs_coeff=0.0, min_rel_coeff=1e-4))

        # every kind of sum with the absolute truncations, and a vector sum with the others, as every truncation function
        # compiles the layers afresh
        obs = PauliString(nq, [:Z, :Z], [4, 5])
        sums = (VectorPauliSum(obs), PauliSum(obs), MultiPauliSum(VectorPauliSum(obs), 4), MultiPauliSum(PauliSum(obs), 4))
        cases = [(psum, truncation) for psum in sums for truncation in truncations[1:2]]
        push!(cases, (sums[1], truncations[3]), (sums[1], truncations[4]))
        for (psum, truncation) in cases
            expec, grad = rewindgradient(layers, psum, layer_params, overlapwithzero; truncation...)
            ref_expec, ref_grad = rewindgradient(rotations, psum, rotation_params, overlapwithzero; truncation...)
            @test expec ≈ ref_expec rtol = 1e-12
            @test reduce(vcat, grad) ≈ ref_grad rtol = 1e-12
        end
    end

    @testset "Rotation layers with a term budget" begin
        nq = 8
        layers = Gate[PauliRotationLayer(symbols, qinds) for _ in 1:4 for (symbols, qinds) in ((:X, 1:nq), ([:Z, :Z], staircasetopology(nq)))]
        params = [fill(0.2 + 0.05 * k, length(layer.gates)) for (k, layer) in enumerate(layers)]
        obs = PauliString(nq, [:Z, :Z], [4, 5])
        max_terms = 40
        @test length(propagate(layers, obs, params; min_abs_coeff=0.0)) > 2 * max_terms

        for psum in (VectorPauliSum(obs), PauliSum(obs), MultiPauliSum(VectorPauliSum(obs), 4))
            exact_expec, exact_grad = rewindgradient(layers, psum, params, overlapwithzero; min_abs_coeff=0.0)

            # a budget that the sum stays within changes nothing but the order in which the rotations of a layer add up,
            # since it takes them one by one
            expec, grad = rewindgradient(layers, psum, params, overlapwithzero; min_abs_coeff=0.0, max_terms=4^nq)
            @test expec ≈ exact_expec && all(isapprox(entry, exact_entry; atol=1e-12) for (entry, exact_entry) in zip(grad, exact_grad))

            # and one that truncates is applied as `propagate` applies it, in both sweeps
            expec, grad = rewindgradient(layers, psum, params, overlapwithzero; min_abs_coeff=0.0, max_terms)
            @test expec ≈ overlapwithzero(propagate(layers, psum, params; min_abs_coeff=0.0, max_terms))
            @test expec != exact_expec
            @test length(grad) == length(params) && all(entry -> all(isfinite, entry), grad)
            @test any(entry -> any(!iszero, entry), grad)
        end
    end

    @testset "Term budget of the backward sweep" begin
        # A tilted-field circuit truncated by weight. Undone on the truncated operator, the backward sweep refills the
        # Pauli strings within the weight, which are far more than the forward sweep ended with.
        nq = 8
        layers = Gate[]
        rotations = Gate[]
        for _ in 1:4
            for (symbols, qinds) in ((:X, 1:nq), (:Z, 1:nq), ([:Z, :Z], staircasetopology(nq)))
                push!(layers, PauliRotationLayer(symbols, qinds))
                append!(rotations, [PauliRotation(symbols, collect(rotation_qinds)) for rotation_qinds in qinds])
            end
        end
        layer_params = [fill(0.2 + 0.05 * k, length(layer.gates)) for (k, layer) in enumerate(layers)]
        rotation_params = reduce(vcat, layer_params)
        obs = PauliString(nq, [:Z, :Z], [4, 5])
        truncation = (; min_abs_coeff=0.0, max_weight=3)
        factor = 1.2

        # the counts of the forward sweep, then of the backward sweep, after every gate
        sweepcounts(counts, n_gates) = counts[1:n_gates], counts[n_gates+1:end]

        sums = (VectorPauliSum(obs), PauliSum(obs), MultiPauliSum(VectorPauliSum(obs), 4))
        for (circuit, params) in ((layers, layer_params), (rotations, rotation_params)), psum in sums
            n_gates = length(circuit)
            gradient(; kwargs...) = rewindgradient(circuit, psum, params, overlapwithzero; truncation..., kwargs...)

            free_counts = @countpaulis free_result = gradient()
            # the budget alone, without the Pauli strings that the backward sweep keeps for their dual
            counts = @countpaulis (expec, grad) = gradient(; backward_terms_factor=factor, keep_rel_dual=Inf)
            forward_counts, backward_counts = sweepcounts(counts, n_gates)
            free_forward_counts, free_backward_counts = sweepcounts(free_counts, n_gates)
            budget = ceil(Int, factor * forward_counts[end])

            # the forward sweep is as without the budget
            @test forward_counts == free_forward_counts && expec == free_result[1]

            # the backward sweep outgrows the budget without it, and stays within it up to the tolerance of `max_terms` with it
            @test maximum(free_backward_counts) > 2 * budget
            @test maximum(backward_counts) <= 1.05 * budget
            @test all(entry -> all(isfinite, entry), grad) && any(entry -> any(!iszero, entry), grad)

            # the Pauli strings kept for their dual are kept beyond the budget, still short of the sweep without it, and
            # bring the gradient closer to the one without it
            kept_counts = @countpaulis (_, kept_grad) = gradient(; backward_terms_factor=factor)
            @test maximum(sweepcounts(kept_counts, n_gates)[2]) < maximum(free_backward_counts)
            graderror(gradient) = sum(abs2, reduce(vcat, gradient) - reduce(vcat, free_result[2]))
            @test graderror(kept_grad) < graderror(grad)

            # a budget that the backward sweep stays within changes nothing
            roomy_expec, roomy_grad = gradient(; backward_terms_factor=100)
            @test roomy_expec == free_result[1]
            @test reduce(vcat, roomy_grad) ≈ reduce(vcat, free_result[2]) rtol = 1e-12

            # with `max_terms`, the backward sweep keeps to the smaller of the two budgets
            max_terms = 200
            @test gradient(; max_terms, backward_terms_factor=100) == gradient(; max_terms)
            counts = @countpaulis gradient(; max_terms=4^nq, backward_terms_factor=factor, keep_rel_dual=Inf)
            @test maximum(sweepcounts(counts, n_gates)[2]) <= 1.05 * budget
        end

        # an operator that the forward sweep truncates to nothing leaves a budget of one Pauli string, not of none
        expec, grad = rewindgradient(rotations, VectorPauliSum(obs), rotation_params, overlapwithzero; min_abs_coeff=10.0, backward_terms_factor=factor)
        @test expec == 0 && all(iszero, grad)
    end

    @testset "Rotation layers with a term budget in one pass" begin
        nq = 8
        rng = MersenneTwister(5)
        layers = Gate[PauliRotationLayer(symbols, qinds) for _ in 1:2 for (symbols, qinds) in ((:X, 1:nq), ([:Z, :Z], bricklayertopology(nq)))]
        params = [0.3 .+ 0.6 .* rand(rng, countparameters(layer)) for layer in layers]
        # every Pauli string on the qubits, so that the sum and the budget are large enough for one pass in both sweeps
        dense = VectorPauliSum(nq, collect(UInt16, 0:4^nq-1), randn(rng, 4^nq))
        max_terms = 20000
        @test PP._layerroute(layers[1], PP.wrapdual(PropagationCache(dense), overlapwithzero); max_terms) === PP._applyrotationlayer!

        for psum in (dense, MultiPauliSum(dense, 4))
            exact_expec, exact_grad = rewindgradient(layers, psum, params, overlapwithzero; min_abs_coeff=0.0)

            # a budget that the sum stays within changes nothing
            expec, grad = rewindgradient(layers, psum, params, overlapwithzero; min_abs_coeff=0.0, max_terms=2 * 4^nq)
            @test expec ≈ exact_expec && all(isapprox(entry, exact_entry; atol=1e-12) for (entry, exact_entry) in zip(grad, exact_grad))

            # and one that truncates is applied as `propagate` applies it in the forward sweep, and its gradient is about
            # as close to the exact one as that of the rotations one by one with the same budget
            expec, grad = rewindgradient(layers, psum, params, overlapwithzero; min_abs_coeff=0.0, max_terms)
            @test expec ≈ overlapwithzero(propagate(layers, psum, params; min_abs_coeff=0.0, max_terms))
            @test expec != exact_expec
            _, onebyone_grad = rewindgradient(layers, psum, params, overlapwithzero; min_abs_coeff=0.0, min_rel_coeff=0.0, max_terms)
            error(gradient) = sqrt(sum(sum(abs2, entry - exact_entry) for (entry, exact_entry) in zip(gradient, exact_grad)))
            @test error(grad) <= 2 * error(onebyone_grad)
        end
    end

    @testset "Layer of rotations acting on different numbers of limbs" begin
        # above 128 qubits a rotation on at most two 64-bit limbs gets a rule for those limbs and one on more limbs a
        # rule for the whole Pauli string, so the rules of this layer have two types
        nq = 144
        psum = PauliSum(nq)
        for qind in 1:nq-1
            add!(psum, [:Z, :Z], [qind, qind + 1], 1.0)
            add!(psum, [:X, :X], [qind, qind + 1], 0.7)
        end
        rotations = Gate[PauliRotation([:X, :Y, :X], [1, 40, 80]), PauliRotation([:Y, :X], [2, 3]), PauliRotation([:Y, :X], [100, 101])]
        params = [0.3, -0.2, 0.5]
        layers, layer_params = torotationlayers(rotations, params)
        @test length(layers) == 1

        for obs in (VectorPauliSum(psum), MultiPauliSum(VectorPauliSum(psum), 4))
            expec, grad = rewindgradient(layers, obs, layer_params, overlapwithzero; min_abs_coeff=0.0)
            ref_expec, ref_grad = rewindgradient(rotations, obs, params, overlapwithzero; min_abs_coeff=0.0)
            @test expec ≈ ref_expec rtol = 1e-12
            @test reduce(vcat, grad) ≈ ref_grad rtol = 1e-12
            @test any(!iszero, ref_grad)
        end
    end

end
