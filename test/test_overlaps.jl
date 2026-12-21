# Test File for stateoverlap.jl
# 
# This file contains unit tests for the following functionalities:
# - Edge cases for overlapwithcomputational.
# - TODO(YT): add tests for other functions in stateoverlap.jl

using Test

const test_cases = [
    "twoZs" => (4, (2, 4), 1.0),
    "oneZ" => (5, (2), -1.0),
    "noZ" => (4, (3), 1.0),
    "noones" => (4, (), 1.0),
]

@testset "Parameterized Tests stateoverlaps" begin

    for (name, (nq, indices, expected)) in test_cases
        @testset "$name" begin

            # SubTest the case where the PauliString is the identity
            pstr = PauliString(nq, :I, nq)
            @test overlapwithcomputational(pstr, indices) == 1.0

        end

        @testset "$name" begin

            # SubTest the case where the PauliString is a Z operator
            pstr = PauliString(nq, [:Z, :Z], [2, 4])
            @test overlapwithcomputational(pstr, indices) == expected

        end

        @testset "$name" begin

            # SubTest the case where the PauliString contains an X/Y operator
            pstr = PauliString(nq, [:X, :Z, :Z], [1, 2, 4])
            @test overlapwithcomputational(pstr, indices) == 0.0

            pstr = PauliString(nq, [:Y], [4])
            @test overlapwithcomputational(pstr, indices) == 0.0

        end
    end

end

@testset "Test scalarproduct" begin

    # Test the scalar product of two Pauli strings
    pstr1 = PauliString(4, [:I, :Z], [1, 2], 1.0)
    pstr2 = PauliString(4, [:X, :Y], [2, 3], -2.0)
    pstr3 = PauliString(4, [:Z, :X], [3, 4], 0.2)

    @test scalarproduct(pstr1, pstr2) == 0.0
    @test scalarproduct(pstr1, pstr3) == 0.0
    @test scalarproduct(pstr2, pstr3) == 0.0

    orig_psum = PauliSum([pstr1, pstr2])
    vector_psum = VectorPauliSum(orig_psum)
    wrapped_psum = wrapcoefficients(orig_psum, PauliFreqTracker)
    for psum in [orig_psum, wrapped_psum, vector_psum]
        @test scalarproduct(psum, pstr3) == scalarproduct(pstr3, psum) == 0.0
        @test scalarproduct(psum, pstr1) == scalarproduct(pstr1, psum) == 1.0
        @test scalarproduct(psum, pstr2) == scalarproduct(pstr2, psum) == 4.0
    end

    for psum1 in [orig_psum, wrapped_psum, vector_psum]
        for psum2 in [orig_psum, wrapped_psum, vector_psum]
            @test scalarproduct(psum1, psum2) == 5.0
        end
    end

    # a dictionary is the cheapest to look up in, an unsorted array the dearest
    @test PB._lookupcost(orig_psum) == 1
    @test PB._lookupcost(vector_psum) == length(vector_psum) + 1
    @test PB._lookupcost(sortterms(vector_psum)) == 2
    @test PB._lookupcost(MultiPauliSum(vector_psum, 2)) <= length(vector_psum) + 1
end


@testset "Test overlapwithpaulisum" begin

    nq = 3

    psum = PauliSum(nq)
    add!(psum, :I, 1, 0.2)
    add!(psum, :X, 2, 0.3)
    add!(psum, :Z, 3, 0.4)
    add!(psum, [:Z, :Z], [1, 2], 0.5)

    vecpsum = VectorPauliSum(psum)

    rho = PauliSum(PauliString(3, :I, 1, 1 / 2^nq))
    vecrho = VectorPauliSum(rho)
    @test overlapwithpaulisum(rho, psum) == overlapwithmaxmixed(psum) == 0.2
    @test overlapwithpaulisum(rho, vecpsum) == overlapwithmaxmixed(vecpsum) == 0.2
    @test overlapwithmaxmixed(PauliString(nq, :I, 1, 0.2)) == 0.2
    @test overlapwithmaxmixed(PauliString(nq, :X, 2, 0.3)) == 0.0
    @test overlapwithpaulisum(vecrho, psum) == overlapwithpaulisum(vecrho, vecpsum) == 0.2


    @test overlapwithplus(rho) == 1 / 2^nq
    @test overlapwithplus(vecrho) == 1 / 2^nq

    which = rand(0:1, nq)
    rho = prod(PauliSum([PauliString(nq, :I, qind, 1 / 2), PauliString(nq, :Z, qind, which[qind] == 0 ? 1 / 2 : -1 / 2)]) for qind in 1:nq)
    @test overlapwithpaulisum(rho, psum) == overlapwithcomputational(psum, findall(which .== 1))

    rho = prod(PauliSum([PauliString(nq, :I, qind, 1 / 2), PauliString(nq, :Z, qind, 1 / 2)]) for qind in 1:nq)
    @test overlapwithpaulisum(rho, psum) == overlapwithzero(psum) == 1.1
end


@testset "thread keyword of the overlaps" begin

    # enough Pauli strings for a threaded sum to split into tasks (run with several threads to exercise it)
    nq = 9
    circ = hardwareefficientcircuit(nq, 4; topology=bricklayertopology(nq))
    thetas = 0.1 .* (1:countparameters(circ))
    pstr = PauliString(nq, :Z, 5)
    vecsum = propagate(circ, VectorPauliSum(pstr), thetas; min_abs_coeff=0.0)
    vectarget = sortterms(propagate(circ, VectorPauliSum(pstr), 1.1 .* thetas; min_abs_coeff=0.0))
    @test length(vecsum) > 2 * PB._MIN_ELEMS_PER_TASK

    # at least one sum of a pair is cheap to look up in: a dictionary or a sorted array
    for psum in (vecsum, PauliSum(vecsum)), target in (vectarget, PauliSum(vectarget))
        @test scalarproduct(target, psum; thread=false) ≈ scalarproduct(target, psum)
        @test scalarproduct(psum, target; thread=false) ≈ scalarproduct(target, psum)
        @test overlapwithpaulisum(target, psum; thread=false) ≈ overlapwithpaulisum(target, psum)
    end
    @test 0 < abs(scalarproduct(vectarget, vecsum; thread=false)) < 1   # neither orthogonal nor equal

    for psum in (vecsum, PauliSum(vecsum))
        @test overlapwithzero(psum; thread=false) ≈ overlapwithzero(psum)
        @test overlapwithplus(psum; thread=false) ≈ overlapwithplus(psum)
        @test overlapwithcomputational(psum, [1, 4]; thread=false) ≈ overlapwithcomputational(psum, [1, 4])
        @test overlapwithmaxmixed(psum; thread=false) == overlapwithmaxmixed(psum)
        # and the filters by the same states
        @test PauliSum(zerofilter(psum; thread=false)) == PauliSum(zerofilter(psum))
        @test PauliSum(plusfilter(psum; thread=false)) == PauliSum(plusfilter(psum))
        @test PauliSum(zerofilter!(deepcopy(psum); thread=false)) == PauliSum(zerofilter(psum))
        @test PauliSum(plusfilter!(deepcopy(psum); thread=false)) == PauliSum(plusfilter(psum))
    end
    @test 0 < length(zerofilter(vecsum)) < length(vecsum)

    # with `thread=false` every Pauli string is visited on the calling thread
    visited = zeros(Bool, Threads.maxthreadid())
    visit(pstr) = (visited[Threads.threadid()] = true; false)
    overlapbyorthogonality(visit, vecsum; thread=false)
    @test findall(visited) == [Threads.threadid()]

    # a single Pauli string has nothing to thread, and takes the keyword all the same
    @test scalarproduct(vecsum, pstr; thread=false) == scalarproduct(pstr, vecsum; thread=false) == scalarproduct(vecsum, pstr)
    @test scalarproduct(pstr, pstr; thread=false) == 1.0
    @test overlapwithpaulisum(vectarget, pstr; thread=false) == overlapwithpaulisum(vectarget, pstr)
    @test overlapwithzero(pstr; thread=false) == overlapwithzero(pstr.term; thread=false) == 1.0
    @test overlapwithplus(pstr; thread=false) == 0.0
    @test overlapwithcomputational(pstr, [5]; thread=false) == -1.0
    @test overlapwithmaxmixed(pstr; thread=false) == 0.0

    # `rewindgradient` hands its `overlapfunc` the propagated sum and then single Pauli strings:
    # one closure with `thread=false` serves both
    expec, grad = rewindgradient(circ, VectorPauliSum(pstr), thetas, psum -> scalarproduct(vectarget, psum))
    serial_expec, serial_grad = rewindgradient(circ, VectorPauliSum(pstr), thetas, psum -> scalarproduct(vectarget, psum; thread=false); thread=false)
    @test serial_expec ≈ expec
    @test serial_grad ≈ grad
end
