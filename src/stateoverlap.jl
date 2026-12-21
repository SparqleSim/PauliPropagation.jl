### This file contains the functions to calculate the overlap between between backpropagated pauli strings and states or general operators.

#     overlapbyorthogonality(orthogonalfunc::Function, psum::PauliSum; thread=true)
#     overlapbyorthogonality(orthogonalfunc::Function, pstr::PauliString)
#     overlapbyorthogonality(orthogonalfunc::Function, pstr::Integer)

# Overlap a `PauliSum`, `PauliString` or integer Pauli string with a state or operator via function 
# that returns true if a Pauli string is orthogonal or not.
# If a Pauli string is orthogonal, it does not contribute, otherwise it contributes with its coefficient.
# This is particularly useful for overlaps with stabilizer states.
# An example `orthogonalfunc` is `containsXorY` which returns true if a Pauli string contains an X or Y Pauli.
function overlapbyorthogonality(orthogonalfunc::F, psum; thread::Bool=true) where {F<:Function}
    overlap_term(pstr, coeff) = overlapbyorthogonality(orthogonalfunc, pstr) * tonumber(coeff)
    return mapreduce(overlap_term, +, psum; init=zero(numcoefftype(psum)), thread)
end


# a single Pauli string has nothing to thread: `thread` is accepted so that one call serves sums and Pauli strings alike
function overlapbyorthogonality(orthogonalfunc::F, pstr::PauliString; thread::Bool=true) where {F<:Function}
    return !orthogonalfunc(pstr) * tonumber(pstr.coeff)
end


function overlapbyorthogonality(orthogonalfunc::F, pstr::Integer; thread::Bool=true) where {F<:Function}
    return !orthogonalfunc(pstr)
end

## For the typical |0> or |+> cases
"""
    overlapwithzero(psum::PauliSum; thread=true)
    overlapwithzero(pstr::PauliString)

Calculates the overlap of a Pauli sum with the zero state |0><0|,
i.e., Tr[psum * |0><0|] = <0|psum|0> or Tr[pstr * |0><0|] = <0|pstr|0>.
With `thread=false`, the overlap is computed on a single thread.
"""
overlapwithzero(pobj; thread::Bool=true) = overlapbyorthogonality(containsXorY, pobj; thread)

"""
    overlapwithplus(psum::PauliSum; thread=true)
    overlapwithplus(pstr::PauliString)

Calculates the overlap of a Pauli sum or Pauli string with the plus state |+><+|,
i.e. Tr[psum * |+><+|] = <+|psum|+> or Tr[pstr * |+><+|] = <+|pstr|+>.
With `thread=false`, the overlap is computed on a single thread.
"""
overlapwithplus(psum; thread::Bool=true) = overlapbyorthogonality(containsYorZ, psum; thread)


# eval against |±i> not implemented


"""
    overlapwithcomputational(psum::PauliSum, onebitinds::Vector{Integer}; thread=true)
    overlapwithcomputational(pstr::PauliString, onebitinds::Vector{Integer})

Calculates the overlap of a Pauli sum or Pauli string with the computational basis state 
which has one-bits at all specified `indices` and zero-bits elsewhere.
If |x><x| is a computational basis state, it we compute Tr[psum * |x><x|] = <x|psum|x> or Tr[pstr * |x><x|] = <x|pstr|x>.
For example, `overlapwithcomputational(psum, [1,2,4])` returns the overlap with `|1101000...>`.
With `thread=false`, the overlap is computed on a single thread.
"""
function overlapwithcomputational(psum, onebitinds; thread::Bool=true)
    signed_coeff(pstr, coeff) = tonumber(coeff) * _calcsignwithones(pstr, onebitinds)
    return mapreduce(signed_coeff, +, psum; init=zero(numcoefftype(psum)), thread)
end


function overlapwithcomputational(pstr::PauliString, onebitinds; thread::Bool=true)
    return _calcsignwithones(pstr.term, onebitinds) * tonumber(pstr.coeff)
end


function _calcsignwithones(pstr, onebitinds)

    # factor is zero unless pstr is entirely I and Z
    if containsXorY(pstr)
        return 0
    end

    # factor is +-1 per the parity of pstr's Z=3 values at the bit=1 indices
    return (-1)^count(i -> getpauli(pstr, i) == 3, onebitinds)
end

"""
    overlapwithmaxmixed(psum::AbstractPauliSum)
    overlapwithmaxmixed(pstr::PauliString)

Calculates the overlap of an `AbstractPauliSum` or `PauliString` with the maximally mixed state I/2^n,
i.e., Tr[psum * I/2^n] or Tr[pstr * I/2^n].
This is a single lookup: `thread` is accepted for a call uniform with the other overlaps, and has no effect.
"""
function overlapwithmaxmixed(psum; thread::Bool=true)
    if length(psum) == 0
        return zero(numcoefftype(psum))
    end

    return getcoeff(psum, zero(paulitype(psum)))
end


function overlapwithmaxmixed(pstr::PauliString; thread::Bool=true)
    return iszero(pstr.term) * tonumber(pstr.coeff)
end

"""
    overlapwithpaulisum(rho::PauliSum, psum::PauliSum; thread=true)

Calculate the overlap of a Pauli sum `psum` and a quantum state `rho` represented in the Pauli basis via another `PauliSum`.
This is equivalent to the trace `Tr[rho * psum]`.
Calls `scalarproduct(rho, psum; thread) * (2^nqubits(rho))` to calculate the overlap.
"""
function overlapwithpaulisum(rho, psum; thread::Bool=true)
    return scalarproduct(rho, psum; thread) * (2^nqubits(rho))
end


"""
    scalarproduct(psum1::AbstractPauliSum, psum2::AbstractPauliSum; thread=true)
    scalarproduct(pstr::PauliString, psum::AbstractPauliSum)
    scalarproduct(psum::AbstractPauliSum, pstr::PauliString)
    scalarproduct(pstr1::PauliString, pstr2::PauliString)

Calculates the scalar product between any combination of `PauliSum` and `PauliString`.
This  calculates the sum of the products of their coefficients for all Pauli strings that are present .
Important: This is not equivalent to the trace `Tr[psum1 * psum2]` but instead  `Tr[psum1 * psum2]/2^n`,
and equivalently for Pauli strings.
The Pauli strings of one sum are looked up in the other, in whichever direction costs less:
a dictionary finds a Pauli string at once, whereas an array sum bisects its sorted prefix and scans the rest.
With `thread=false`, the scalar product is computed on a single thread, e.g. when the caller already threads over many sums.
With a `PauliString` there is a single lookup and nothing to thread: `thread` is accepted so that one call serves
sums and Pauli strings alike, as the `overlapfunc` of `rewindgradient` needs.
"""
function scalarproduct(psum1::AbstractPauliSum, psum2::AbstractPauliSum; thread::Bool=true)
    if length(psum2) * PropagationBase._lookupcost(psum1) <= length(psum1) * PropagationBase._lookupcost(psum2)
        return _scalarproduct(psum1, psum2; thread)
    end
    return _scalarproduct(psum2, psum1; thread)
end

function _scalarproduct(lookup_psum, loop_psum; thread::Bool=true)
    _checknumberofqubits(lookup_psum, loop_psum)

    CType = promote_type(numcoefftype(lookup_psum), numcoefftype(loop_psum))
    coeff_product(pstr, coeff) = tonumber(getcoeff(lookup_psum, pstr)) * tonumber(coeff)

    # looping over the iter psum because we are only looking for collisions
    return mapreduce(coeff_product, +, loop_psum; init=float(zero(CType)), thread)
end


function scalarproduct(pstr::PauliString, psum::AbstractPauliSum; thread::Bool=true)
    _checknumberofqubits(pstr, psum)
    return tonumber(getcoeff(psum, pstr)) * tonumber(pstr.coeff)

end

scalarproduct(psum::AbstractPauliSum, pstr::PauliString; thread::Bool=true) = scalarproduct(pstr, psum)



function scalarproduct(pstr1::PauliString, pstr2::PauliString; thread::Bool=true)
    _checknumberofqubits(pstr1, pstr2)

    if pstr1.term != pstr2.term
        return zero(numcoefftype(pstr1))
    end

    # at this point the two Pauli strings are the same
    # so we can just multiply the coefficients
    return tonumber(pstr1.coeff) * tonumber(pstr2.coeff)
end



# returns a new filtered dictionary, but doesn't overlap with anything
"""
    zerofilter(psum; thread=true)

Return a filtered Pauli sum with only Pauli strings that are not orthogonal to the zero state |0><0|.
With `thread=false`, the Pauli sum is filtered on a single thread.
"""
zerofilter(psum; thread::Bool=true) = filterterms(!containsXorY, psum; thread)

"""
    zerofilter!(psum; thread=true)

Filter a Pauli sum in-place with only Pauli strings that are not orthogonal to the zero state |0><0|.
With `thread=false`, the Pauli sum is filtered on a single thread.
"""
zerofilter!(psum; thread::Bool=true) = filterterms!(!containsXorY, psum; thread)

"""
    plusfilter(psum; thread=true)

Return a filtered Pauli sum with only Pauli strings that are not orthogonal to the plus state |+><+|.
With `thread=false`, the Pauli sum is filtered on a single thread.
"""
plusfilter(psum; thread::Bool=true) = filterterms(!containsYorZ, psum; thread)

"""
    plusfilter!(psum; thread=true)

Filter a Pauli sum in-place with only Pauli strings that are not orthogonal to the plus state |+><+|.
With `thread=false`, the Pauli sum is filtered on a single thread.
"""
plusfilter!(psum; thread::Bool=true) = filterterms!(!containsYorZ, psum; thread)




