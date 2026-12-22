# Test File for symmetries.jl
using Test
using PauliPropagation: canonicalform

function get_psum(nq)
    """
    Create a PauliSum with terms that can be merged by translational symmetries.
    """
    input_psum = PauliSum(nq)
    add!(input_psum, :Z, 3)
    add!(input_psum, :Z, 6)
    add!(input_psum, :Z, 5)
    add!(input_psum, [:X], [5], 0.5)
    add!(input_psum, [:X, :Z], [2, 5])
    add!(input_psum, [:Z, :X], [2, 5], 0.5)
    add!(input_psum, [:X, :Y, :Z], [1, 3, 6])
    add!(input_psum, [:Y, :X, :Z], [1, 2, 4])

    return input_psum
end


@testset "Translation 1d merging" begin
    nq = 6
    input_psum = get_psum(nq)

    expected_psum = PauliSum(nq)
    add!(expected_psum, :Z, 1, 3)
    add!(expected_psum, [:Z, :X], [1, 4], 1.5)
    add!(expected_psum, [:X], [1], 0.5)
    add!(expected_psum, [:Y, :X, :Z], [1, 2, 4], 1)
    add!(expected_psum, [:Z, :X, :Y], [1, 2, 4], 1)

    merged_psum = translationmerge(input_psum)
    @test merged_psum == expected_psum

    merged_vecpsum = translationmerge(VectorPauliSum(input_psum))
    @test PauliSum(merged_vecpsum) == expected_psum

end

@testset "Full shiftup 2D translation merging" begin
    nx, ny = 3, 2
    nq = nx * ny
    input_psum = get_psum(nq)

    expected_psum = PauliSum(nq)
    add!(expected_psum, :Z, 1, 3)
    add!(expected_psum, [:Z, :X], [1, 4], 1.5)
    add!(expected_psum, [:X], [1], 0.5)
    add!(expected_psum, [:Y, :X, :Z], [1, 2, 4], 2)

    # test merging with shiftup
    @test translationmerge(input_psum, nx, ny) == expected_psum

    merged_vecpsum = translationmerge(VectorPauliSum(input_psum), nx, ny)
    @test PauliSum(merged_vecpsum) == expected_psum

end

@testset "Out-of-place merging does not mutate its input" begin
    vpsum = VectorPauliSum(get_psum(6))
    original = deepcopy(vpsum)

    for merged in (translationmerge(vpsum), translationmerge(vpsum, 3, 2), reflectionmerge(vpsum), reflectionmerge(vpsum, 3, 2), permutationmerge(vpsum))
        @test vpsum.terms == original.terms
        @test vpsum.coeffs == original.coeffs
        @test merged.terms !== vpsum.terms
    end
end

@testset "Reflection 1d merging" begin
    nq = 6
    input_psum = PauliSum(nq)
    add!(input_psum, :Z, 1)
    add!(input_psum, :Z, 6)                     # mirror image of Z on site 1
    add!(input_psum, [:X, :Y], [2, 3])
    add!(input_psum, [:Y, :X], [4, 5], 0.5)     # mirror image of XY on sites 2, 3
    add!(input_psum, [:X, :Y], [4, 5])          # not a mirror image (order matters)

    # representatives are the lowest integers, i.e. the images on the lower sites
    expected_psum = PauliSum(nq)
    add!(expected_psum, :Z, 1, 2)
    add!(expected_psum, [:X, :Y], [2, 3], 1.5)
    add!(expected_psum, [:Y, :X], [2, 3])

    @test reflectionmerge(input_psum) == expected_psum
    @test PauliSum(reflectionmerge(VectorPauliSum(input_psum))) == expected_psum
    @test PauliSum(reflectionmerge!(VectorPauliSum(input_psum))) == expected_psum
    @test PauliSum(reflectionmerge!(PropagationCache(VectorPauliSum(input_psum)))) == expected_psum
    @test PauliSum(reflectionmerge(PropagationCache(input_psum))) == expected_psum
    @test PauliSum(reflectionmerge!(MultiPauliSum(input_psum, 4))) == expected_psum
end

@testset "Reflection 2d merging" begin
    # 3x2 grid, sites numbered row by row:
    #   1 2 3
    #   4 5 6
    nx, ny = 3, 2
    nq = nx * ny
    input_psum = PauliSum(nq)
    add!(input_psum, :Z, 1)             # corner
    add!(input_psum, :Z, 3)             # x-mirror of site 1
    add!(input_psum, :Z, 4)             # y-mirror of site 1
    add!(input_psum, :Z, 6)             # x- and y-mirror of site 1
    add!(input_psum, :Z, 2)             # top middle: only y-mirror is site 5
    add!(input_psum, [:X, :Y], [1, 2])  # -> ZYX-type images: [Y,X] on (2,3), [X,Y] on (4,5), [Y,X] on (5,6)
    add!(input_psum, [:Y, :X], [5, 6], 2.0)

    # both mirrors (default): full point group of the rectangle
    expected_both = PauliSum(nq)
    add!(expected_both, :Z, 1, 4)
    add!(expected_both, :Z, 2)
    add!(expected_both, [:X, :Y], [1, 2], 3.0)
    @test reflectionmerge(input_psum, nx, ny) == expected_both
    @test PauliSum(reflectionmerge(VectorPauliSum(input_psum), nx, ny)) == expected_both
    @test PauliSum(reflectionmerge!(VectorPauliSum(input_psum), nx, ny)) == expected_both
    @test PauliSum(reflectionmerge!(PropagationCache(VectorPauliSum(input_psum)), nx, ny)) == expected_both
    @test PauliSum(reflectionmerge(PropagationCache(input_psum), nx, ny)) == expected_both
    @test PauliSum(reflectionmerge!(MultiPauliSum(input_psum, 4), nx, ny)) == expected_both

    # x-mirror only: site 1 ~ 3, 4 ~ 6, but 1 !~ 4
    expected_x = PauliSum(nq)
    add!(expected_x, :Z, 1, 2)
    add!(expected_x, :Z, 4, 2)
    add!(expected_x, :Z, 2)
    add!(expected_x, [:X, :Y], [1, 2])
    add!(expected_x, [:X, :Y], [4, 5], 2.0)
    @test reflectionmerge(input_psum, nx, ny; axes=1) == expected_x
    @test reflectionmerge(input_psum, nx, ny; axes=(1,)) == expected_x

    # y-mirror only: site 1 ~ 4, 3 ~ 6, 2 ~ 5, but 1 !~ 3
    expected_y = PauliSum(nq)
    add!(expected_y, :Z, 1, 2)
    add!(expected_y, :Z, 3, 2)
    add!(expected_y, :Z, 2)
    add!(expected_y, [:X, :Y], [1, 2])
    add!(expected_y, [:Y, :X], [2, 3], 2.0)
    @test reflectionmerge(input_psum, nx, ny; axes=2) == expected_y

    # validation
    @test_throws ArgumentError reflectionmerge(input_psum, 2, 2)
    @test_throws ArgumentError reflectionmerge!(VectorPauliSum(input_psum), 2, 2)
    @test_throws ArgumentError reflectionmerge(input_psum, nx, ny; axes=3)
    @test_throws ArgumentError reflectionmerge(input_psum, nx, ny; axes=())
end

@testset "Permutation merging" begin
    nq = 6
    input_psum = PauliSum(nq)
    # three strings with one X, one Y and one Z each, on different sites and in different orders
    add!(input_psum, [:X, :Y, :Z], [1, 2, 3])
    add!(input_psum, [:Z, :Y, :X], [4, 5, 6], 0.5)
    add!(input_psum, [:Y, :Z, :X], [1, 4, 6], 0.25)
    # two strings with two Z each
    add!(input_psum, [:Z, :Z], [1, 6])
    add!(input_psum, [:Z, :Z], [3, 4], 2.0)
    # a string with an X only, and one with a Y only: not equivalent to each other
    add!(input_psum, :X, 5)
    add!(input_psum, :Y, 5)

    expected_psum = PauliSum(nq)
    add!(expected_psum, [:X, :Y, :Z], [1, 2, 3], 1.75)
    add!(expected_psum, [:Z, :Z], [1, 2], 3.0)
    add!(expected_psum, :X, 1)
    add!(expected_psum, :Y, 1)

    @test permutationmerge(input_psum) == expected_psum
    @test PauliSum(permutationmerge(VectorPauliSum(input_psum))) == expected_psum
    @test PauliSum(permutationmerge!(VectorPauliSum(input_psum))) == expected_psum
    @test PauliSum(permutationmerge!(PropagationCache(VectorPauliSum(input_psum)))) == expected_psum
    @test PauliSum(permutationmerge(PropagationCache(input_psum))) == expected_psum
    @test PauliSum(permutationmerge!(MultiPauliSum(input_psum, 4))) == expected_psum

    # permutation symmetry contains translation and reflection symmetry
    psum = get_psum(6)
    @test permutationmerge(translationmerge(psum)) == permutationmerge(psum)
    @test permutationmerge(reflectionmerge(psum, 3, 2)) == permutationmerge(psum)
end

@testset "translationmerge accepts a propagation cache" begin
    nq = 6
    nx, ny = 3, 2
    input_psum = get_psum(nq)

    for psum in (input_psum, VectorPauliSum(input_psum))
        @test PauliSum(translationmerge(PropagationCache(psum))) == PauliSum(translationmerge(psum))
        @test PauliSum(translationmerge(PropagationCache(psum), nx, ny)) == PauliSum(translationmerge(psum, nx, ny))
    end
end

@testset "thread=false matches thread=true" begin
    vpsum = VectorPauliSum(get_psum(6))

    @test PauliSum(translationmerge(vpsum; thread=false)) == PauliSum(translationmerge(vpsum; thread=true))
    @test PauliSum(translationmerge(vpsum, 3, 2; thread=false)) == PauliSum(translationmerge(vpsum, 3, 2; thread=true))
    @test PauliSum(reflectionmerge(vpsum; thread=false)) == PauliSum(reflectionmerge(vpsum; thread=true))
    @test PauliSum(reflectionmerge(vpsum, 3, 2; axes=1, thread=false)) == PauliSum(reflectionmerge(vpsum, 3, 2; axes=1, thread=true))
    @test PauliSum(permutationmerge(vpsum; thread=false)) == PauliSum(permutationmerge(vpsum; thread=true))
end

@testset "translationmerge grid dimension mismatch" begin
    nq = 6
    input_psum = get_psum(nq)

    # nx * ny must equal nqubits(psum)
    @test_throws ArgumentError translationmerge(input_psum, 2, 4)
    @test_throws ArgumentError translationmerge(input_psum, 4, 1)
    @test_throws ArgumentError translationmerge(VectorPauliSum(input_psum), 2, 4)

    # sanity check: matching dimensions do not throw
    @test translationmerge(input_psum, 2, 3) isa PauliSum
end

@testset "Symmetry merging on a propagated cache" begin
    # `propagate!` leaves the cache with a full sorted-prefix marker,
    # and `symmetrymerge!`'s in-place term remapping used to leave it stale, so `merge!`
    # took the sorted-tail fast path and silently skipped deduplication.
    nq = 6
    circuit = [PauliRotation([:X, :X], [1, 2]), PauliRotation([:Y, :Y], [3, 4])]
    thetas = [0.3, 0.7]

    for mergecall! in (permutationmerge!, translationmerge!, reflectionmerge!)
        psum = get_psum(nq)
        prop_cache = PropagationCache(VectorPauliSum(psum))
        propagate!(circuit, prop_cache, thetas; min_abs_coeff=0.0)
        mergecall!(prop_cache)

        # reference through the dict-backed path, which has no cache invariants
        expected = mergecall!(propagate(circuit, psum, thetas; min_abs_coeff=0.0))

        merged_psum = PauliSum(nq)
        for (pstr, coeff) in zip(PauliPropagation.activeterms(prop_cache), PauliPropagation.activecoeffs(prop_cache))
            add!(merged_psum, pstr, coeff)
        end
        @test merged_psum == expected
        # in particular the duplicates were actually merged away
        @test length(prop_cache) == length(expected)
    end
end

@testset "symmetrymerge takes the map first and works on every backend" begin
    nq = 6
    input_psum = get_psum(nq)
    expected_psum = translationmerge(input_psum)
    mapfunc = canonicalform(TranslationSymmetry(nq), getinttype(nq))

    @test symmetrymerge(mapfunc, input_psum) == expected_psum
    @test PauliSum(symmetrymerge(mapfunc, VectorPauliSum(input_psum))) == expected_psum
    @test PauliSum(symmetrymerge(mapfunc, MultiPauliSum(input_psum, 4))) == expected_psum
    @test PauliSum(symmetrymerge(mapfunc, MultiPauliSum(VectorPauliSum(input_psum), 4))) == expected_psum
    @test PauliSum(symmetrymerge(mapfunc, PropagationCache(VectorPauliSum(input_psum)))) == expected_psum
end

@testset "translationmerge! merges in place and returns its input" begin
    nq = 6
    nx, ny = 3, 2
    expected_1d = translationmerge(get_psum(nq))
    expected_2d = translationmerge(get_psum(nq), nx, ny)

    for tosum in (identity, VectorPauliSum, psum -> MultiPauliSum(psum, 4))
        psum_1d = tosum(get_psum(nq))
        @test translationmerge!(psum_1d) === psum_1d
        @test PauliSum(psum_1d) == expected_1d

        psum_2d = tosum(get_psum(nq))
        @test translationmerge!(psum_2d, nx, ny) === psum_2d
        @test PauliSum(psum_2d) == expected_2d
    end

    prop_cache = PropagationCache(VectorPauliSum(get_psum(nq)))
    @test translationmerge!(prop_cache) === prop_cache
    @test PauliSum(prop_cache) == expected_1d
end

@testset "translationmerge! on a propagated cache" begin
    # propagate! leaves a full sorted prefix behind, which remapping the terms must invalidate
    # so that merge! deduplicates instead of taking the sorted-tail path
    nq = 6
    circuit = [PauliRotation([:X, :X], [1, 2]), PauliRotation([:Y, :Y], [3, 4])]
    thetas = [0.3, 0.7]
    expected = translationmerge!(propagate(circuit, get_psum(nq), thetas; min_abs_coeff=0.0))

    for psum in (get_psum(nq), VectorPauliSum(get_psum(nq)), MultiPauliSum(get_psum(nq), 4))
        prop_cache = PropagationCache(psum)
        propagate!(circuit, prop_cache, thetas; min_abs_coeff=0.0)
        translationmerge!(prop_cache)

        @test PauliSum(prop_cache) == expected
        @test length(prop_cache) == length(expected)
    end
end
