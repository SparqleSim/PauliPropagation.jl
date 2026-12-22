# Test File for groups.jl and symmetrypropagate.jl
using Test
using Random: MersenneTwister
using PauliPropagation: elements, generators, canonicalform, orbitsize, _insertsymmetrymerges, _sitemoves, _permutesites

const PERIODIC_CHAIN = bricklayertopology(6; periodic=true)
const PERIODIC_GRID = rectangletopology(3, 2; periodic=true)

# groups on 6 qubits, each with a topology that is symmetric under it
const SYMMETRIES = [
    (TranslationSymmetry(6), PERIODIC_CHAIN),
    (TranslationSymmetry(3, 2), PERIODIC_GRID),
    (ReflectionSymmetry(6), bricklayertopology(6)),
    (ReflectionSymmetry(3, 2), rectangletopology(3, 2)),
    (ReflectionSymmetry(3, 2; axes=2), rectangletopology(3, 2)),
    (CombinedSymmetry(TranslationSymmetry(3, 2), ReflectionSymmetry(3, 2)), PERIODIC_GRID),
    (SiteSymmetry(6, [[2, 3, 4, 5, 6, 1], [6, 5, 4, 3, 2, 1]]), PERIODIC_CHAIN),
    (PermutationSymmetry(6), [(i, j) for i in 1:6 for j in i+1:6]),
    (PermutationSymmetry(6, [1:2:5, 2:2:6]), [(i, j) for i in 1:2:5 for j in 2:2:6]),
]

function random_psum(nq, n_terms)
    rng = MersenneTwister(3)
    psum = PauliSum(nq)
    for _ in 1:n_terms
        add!(psum, rand(rng, [:I, :X, :Y, :Z], nq), collect(1:nq), rand(rng))
    end
    return psum
end

# the coefficients agree, where Pauli strings that cancel can be missing in one of the sums
function same_psum(psum1, psum2; atol=1e-12)
    psum1, psum2 = PauliSum(psum1), PauliSum(psum2)
    return all(isapprox(getcoeff(psum1, pstr), getcoeff(psum2, pstr); atol) for pstr in union(paulis(psum1), paulis(psum2)))
end

function largest_sum(circuit, psum)
    prop_cache = PropagationCache(VectorPauliSum(psum))
    return @peakpaulis propagate!(circuit, prop_cache; min_abs_coeff=0)
end


@testset "Groups against their elements" begin
    for G in [first.(SYMMETRIES); TranslationSymmetry(3, 2, 2); ReflectionSymmetry(3, 2, 2); ReflectionSymmetry(3, 1, 2; axes=(1, 2))]
        nq = nqubits(G)
        TT = getinttype(nq)
        # all products of the generators
        perms = elements(SiteSymmetry(nq, generators(G)))
        if !(G isa PermutationSymmetry)
            @test first(elements(G)) == 1:nq
            @test length(elements(G)) == length(perms)
            @test Set(elements(G)) == Set(perms)
        end

        canonical, orbit_size = canonicalform(G, TT), orbitsize(G, TT)
        is_correct(pstr) = begin
            orbit = unique(_permutesites(pstr, _sitemoves(TT, perm)) for perm in perms)
            canonical(pstr) in orbit && allequal(canonical.(orbit)) && orbit_size(pstr) == length(orbit)
        end
        @test all(is_correct, rand(MersenneTwister(1), TT(0):TT(4^nq - 1), 50))
    end

    # moving the Pauli on site i to site perm[i]
    perm = [3, 1, 2, 6, 4, 5]
    pstr = symboltoint([:X, :Y, :Z, :I, :X, :Z])
    @test _permutesites(pstr, _sitemoves(typeof(pstr), perm)) == symboltoint([:Y, :Z, :X, :X, :Z, :I])

    @test_throws ArgumentError SiteSymmetry(3, [[1, 1, 2]])
    @test_throws ArgumentError SiteSymmetry(12, [[2:12; 1], [2; 1; 3:12]])
    @test_throws ArgumentError ReflectionSymmetry(3, 2; axes=3)
    @test_throws ArgumentError PermutationSymmetry(4, [1:2, 2:3])
    @test_throws ArgumentError CombinedSymmetry(TranslationSymmetry(4), TranslationSymmetry(5))
    # the products of these two are not a group
    @test_throws ArgumentError CombinedSymmetry(ReflectionSymmetry(4), SiteSymmetry(4, [[2, 1, 3, 4]]))
end


@testset "symmetrypropagate is exact" begin
    psum = random_psum(6, 4)
    for (G, topology) in SYMMETRIES
        circuit = heisenbergtrottercircuit(6, 2; topology)
        thetas = fill(0.37, countparameters(circuit))
        for heisenberg in (true, false)
            expected = symmetrymerge(G, propagate(circuit, psum, thetas; heisenberg, min_abs_coeff=0))
            is_exact(; kwargs...) = same_psum(symmetrypropagate(G, circuit, VectorPauliSum(psum), thetas; heisenberg, min_abs_coeff=0, kwargs...), expected)
            @test is_exact() && is_exact(; reorder=false) && is_exact(; subgroups=false)
        end
    end

    G, topology = SYMMETRIES[6]
    circuit = tfitrottercircuit(6, 2; topology)
    thetas = fill(0.37, countparameters(circuit))
    expected = symmetrymerge(G, propagate(circuit, psum, thetas; min_abs_coeff=0))
    for thing in (psum, VectorPauliSum(psum), MultiPauliSum(psum, 4))
        merged = symmetrypropagate(G, circuit, thing, thetas; min_abs_coeff=0)
        @test typeof(merged) == typeof(thing)
        @test same_psum(merged, expected)
    end

    # the circuit has the same result in both pictures and as layers
    merging_circuit = _insertsymmetrymerges(G, circuit, thetas)
    expected_schrodinger = symmetrymerge(G, propagate(circuit, psum, thetas; heisenberg=false, min_abs_coeff=0))
    @test same_psum(propagate(merging_circuit, VectorPauliSum(psum); heisenberg=false, min_abs_coeff=0), expected_schrodinger)
    layered_circuit, layered_thetas = torotationlayers(circuit, thetas)
    @test same_psum(symmetrypropagate(G, layered_circuit, VectorPauliSum(psum), layered_thetas; min_abs_coeff=0), expected)
    @test same_psum(symmetrypropagate(G, freeze(layered_circuit, layered_thetas), VectorPauliSum(psum); min_abs_coeff=0), expected)

    # angles and coefficients keep their number type
    big_psum = PauliSum(BigFloat, 6)
    add!(big_psum, :Z, 1, big(1.0))
    big_thetas = fill(big"0.37", length(thetas))
    big_expected = symmetrymerge(G, propagate(circuit, big_psum, big_thetas; min_abs_coeff=0))
    @test same_psum(symmetrypropagate(G, circuit, big_psum, big_thetas; min_abs_coeff=0), big_expected; atol=1e-40)
end


@testset "Circuits with other gates" begin
    G = CombinedSymmetry(TranslationSymmetry(6), ReflectionSymmetry(6))
    circuit = Gate[
        [CliffordGate(:H, i) for i in 1:6];
        [TGate(i) for i in 1:6];
        # the same gate with its qubits in both orders
        [CliffordGate(:CZ, isodd(i) ? [i, i + 1] : [mod1(i + 1, 6), i]) for i in 1:6];
        [FrozenGate(DepolarizingNoise(i), 0.1) for i in 1:6];
        [FrozenGate(AmplitudeDampingNoise(i), 0.1) for i in 1:6];
        [PauliRotation(:Y, i, 0.2) for i in 1:6]
    ]
    psum = random_psum(6, 4)
    @test same_psum(symmetrypropagate(G, circuit, psum; min_abs_coeff=0), symmetrymerge(G, propagate(circuit, psum; min_abs_coeff=0)))

    # a `SymmetryMerge` placed by hand between steps that are symmetric, whose gates are only symmetric together
    step = Gate[gate for i in 1:2:5 for gate in (CliffordGate(:CNOT, [i, i + 1]), PauliRotation(:Z, i + 1, 0.3), CliffordGate(:CNOT, [i, i + 1]))]
    pairs = SiteSymmetry(6, [[3, 4, 5, 6, 1, 2], [2, 1, 3, 4, 5, 6]])
    by_hand = Gate[SymmetryMerge(pairs); step; [PauliRotation(:X, i, 0.4) for i in 1:6]; SymmetryMerge(pairs); step; SymmetryMerge(pairs)]
    without_merges = filter(gate -> !(gate isa SymmetryMerge), by_hand)
    @test same_psum(propagate(by_hand, psum; min_abs_coeff=0), symmetrymerge(pairs, propagate(without_merges, psum; min_abs_coeff=0)))
    @test_throws ArgumentError _insertsymmetrymerges(pairs, step)
end


@testset "Merging inside layers keeps the sum small" begin
    G, topology = SYMMETRIES[8]
    circuit = tfitrottercircuit(6, 2; topology)
    psum = PauliSum(6)
    for i in 1:6
        add!(psum, :Z, i)
    end
    thetas = fill(0.37, countparameters(circuit))
    inside_layers = largest_sum(_insertsymmetrymerges(G, circuit, thetas), psum)
    between_layers = largest_sum(_insertsymmetrymerges(G, circuit, thetas; subgroups=false), psum)
    without_merges = largest_sum(freeze(circuit, thetas), psum)
    @test inside_layers < between_layers < without_merges
end


@testset "Circuits without the symmetry are refused" begin
    G = TranslationSymmetry(6)
    psum = random_psum(6, 2)
    circuit = tfitrottercircuit(6, 1; topology=PERIODIC_CHAIN)
    thetas = fill(0.1, countparameters(circuit))

    open_circuit = tfitrottercircuit(6, 1)
    @test_throws "not symmetric" symmetrypropagate(G, open_circuit, psum, fill(0.1, countparameters(open_circuit)))
    @test_throws "not symmetric" symmetrypropagate(G, circuit, psum, collect(range(0.1, 0.2, length(thetas))))
    @test_throws "not symmetric" symmetrypropagate(G, [CliffordGate(:H, i) for i in 1:5], psum)
    # equal up to the direction of the gates
    @test_throws "not symmetric" symmetrypropagate(ReflectionSymmetry(2), [CliffordGate(:CNOT, [1, 2])], PauliSum(2))

    @test_throws ArgumentError symmetrypropagate(TranslationSymmetry(5), circuit, psum, thetas)
    @test_throws ArgumentError _insertsymmetrymerges(G, _insertsymmetrymerges(G, circuit, thetas))
    @test_throws ArgumentError propagate([SymmetryMerge(TranslationSymmetry(5))], psum)
end


@testset "Gradient on merged sums" begin
    overlapfunc(psum) = overlapwithplus(psum) + 0.7 * overlapwithzero(psum)
    psum = PauliSum(6)
    for i in 1:6
        add!(psum, :Z, i)
        add!(psum, :X, i, 0.3)
    end

    for index in (1, 6, 8, 9)
        G, topology = SYMMETRIES[index]
        circuit = Gate[[PauliRotation(:Y, i) for i in 1:6]; heisenbergtrottercircuit(6, 1; topology); [TGate(i) for i in 1:6]]
        thetas = fill(0.3, countparameters(circuit))
        expected_value, expected_gradient = rewindgradient(circuit, psum, thetas, overlapfunc; min_abs_coeff=0)
        value, gradient = rewindgradient(circuit, VectorPauliSum(psum), thetas, overlapfunc; symmetry=G, min_abs_coeff=0)
        @test value ≈ expected_value
        @test gradient ≈ expected_gradient
    end

    # the backward sweep merges inside layers as well
    G, topology = SYMMETRIES[8]
    circuit = tfitrottercircuit(6, 2; topology)
    thetas = fill(0.3, countparameters(circuit))
    inside_layers = @peakpaulis rewindgradient(circuit, psum, thetas, overlapfunc; symmetry=G, min_abs_coeff=0)
    between_layers = @peakpaulis rewindgradient(circuit, psum, thetas, overlapfunc; symmetry=G, subgroups=false, min_abs_coeff=0)
    without_merges = @peakpaulis rewindgradient(circuit, psum, thetas, overlapfunc; min_abs_coeff=0)
    @test inside_layers < between_layers < without_merges

    G, topology = SYMMETRIES[6]
    circuit = tfitrottercircuit(6, 2; topology)
    thetas = fill(0.3, countparameters(circuit))
    layered_circuit, layered_thetas = torotationlayers(circuit, thetas)
    _, expected_gradient = rewindgradient(layered_circuit, psum, layered_thetas, overlapfunc; min_abs_coeff=0)
    for thing in (psum, MultiPauliSum(psum, 4))
        _, gradient = rewindgradient(layered_circuit, thing, layered_thetas, overlapfunc; symmetry=G, min_abs_coeff=0)
        @test gradient ≈ expected_gradient
    end

    # for an observable without the symmetry, the derivative by the angle that a layer shares
    single = VectorPauliSum(PauliSum(PauliString(6, :Z, 1)))
    _, expected_gradient = rewindgradient(layered_circuit, single, layered_thetas, overlapfunc; min_abs_coeff=0)
    _, gradient = rewindgradient(layered_circuit, single, layered_thetas, overlapfunc; symmetry=G, min_abs_coeff=0)
    @test sum.(gradient) ≈ sum.(expected_gradient)

    # a merge cannot be undone
    @test_throws AssertionError rewindgradient([circuit; SymmetryMerge(G)], psum, thetas, overlapfunc)
end
