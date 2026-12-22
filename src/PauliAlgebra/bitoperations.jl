"""
    getinttype(nqubits::Integer)

Function to return an integer type that can hold `nqubits`.
This is the type that will be used internally for representing Pauli strings.
Up to 64 qubits it is the smallest machine integer that holds two bits per qubit, above that an `NTupleInteger` of as many 64-bit limbs as the qubits need.
"""
function getinttype(nqubits::Integer)
    # we need 2 bits per qubit
    nbits = 2 * nqubits

    if nbits <= 8
        return UInt8
    elseif nbits <= 16
        return UInt16
    elseif nbits <= 32
        return UInt32
    elseif nbits <= 64
        return UInt64
    elseif nbits <= 128
        return UInt128
    end

    # an `Int` limb count, so that every integer type of `nqubits` gives the same type
    return NTupleInteger{Int(cld(nbits, 64))}
end


# This function counts the number of 00 bit pairs in the integer Pauli string.
function _countbitweight(pstr::PauliStringType)
    # get our super bit mask looking like ....1010101.
    mask = alternatingmask(pstr)

    # m1 carries the 1's of the Paulis on odd bits 
    m1 = pstr & mask

    # m2 carries the 1's of the pauliP on even bits
    m2 = pstr & (mask << 1)

    # OR between m1 and left-shifted m2 to get 1's where either m1 or m2 arre 1
    res = m1 | (m2 >> 1)

    # count 1's to get the number of non-identity Paulis
    return count_ones(res)
end


# This function counts the number of 01 (X) or 10 (Y) bit pairs in the integer Pauli string.
function _countbitxy(pstr::PauliStringType)
    # we use that 01 and 10 have exactly one 1 and one 0

    # get our super bit mask looking like ....1010101.
    mask = alternatingmask(pstr)

    # XOR to put 1's where the bits are different
    op = pstr ⊻ (pstr >> 1)

    # AND with the mask to extract the 1's
    op = op & mask

    # count 1's to get the number of X or Y Paulis
    return count_ones(op)
end


# This function counts the number of 10 (Y) or 11 (Z) bit pairs in the integer Pauli string.
function _countbityz(pstr::PauliStringType)
    # we use that both have a 1 on the left bit

    # get our super bit mask looking like ....1010101.
    mask = alternatingmask(pstr)

    # AND with the shifted mask to extract the 1's on the left bit
    op = pstr & (mask << 1)

    # count 1's to get the number of Y or Z Paulis
    return count_ones(op)
end


### Count X, Y, Z occurrences in PauliString ###
function _countbitx(pstr::PauliStringType)

    # super bit mask 
    mask_x = alternatingmask(pstr) # ....1010101 representing XXX...
    mask_y = mask_x << 1  # ...101010 representing YYY...

    # AND with NOT of Y to get only X
    xs = (pstr & mask_x) & ((~pstr & mask_y) >> 1) # Shift right to align

    # count 1 pairs to get the number of X Paulis
    return count_ones(xs)
end

function _countbity(pstr::PauliStringType)

    # super bit mask 
    mask_x = alternatingmask(pstr) # ....1010101 representing XXX...
    mask_y = mask_x << 1  # ...101010 representing YYY...

    # And with NOT of X to get only Y
    op = ((pstr & mask_y) >> 1 ) & (~pstr & mask_x)  # Shift right to align
    
    # count 1's to get the number of Y Paulis
    return count_ones(op)
end

function _countbitz(pstr::PauliStringType)

    # super bit mask 
    mask_x = alternatingmask(pstr) # ....1010101 representing XXX...
    mask_y = mask_x << 1  # ...101010 representing YYY...

    # AND with both masks to extract the 1's on both bits
    op = ((pstr & mask_y) >> 1 ) & (pstr & mask_x)  

    # count 1's to get the number of Z Paulis
    return count_ones(op)
end


# This function checks if two integer Pauli strings commute.
function _bitcommutes(pstr1::PauliStringType, pstr2::PauliStringType)

    mask0 = alternatingmask(pstr1)
    mask1 = mask0 << 1

    # obtain the left (then right) bits of each Pauli pair, in-place
    aBits0 = mask0 & pstr1
    aBits1 = mask1 & pstr1
    bBits0 = mask0 & pstr2
    bBits1 = mask1 & pstr2

    # shift left bits to align with right bits
    aBits1 = aBits1 >> 1
    bBits1 = bBits1 >> 1

    # sets '10' at every Pauli index where individual pairs don't commute
    flags = (aBits0 & bBits1) ⊻ (aBits1 & bBits0)

    # strings commute if parity of non-commuting pairs is even
    return (count_ones(flags) % 2) == 0
end


# XOR between two Pauli different non-identity strings gives the third one. Ignores signs or any coefficient.
_bitpaulimultiply(pstr1::PauliStringType, pstr2::PauliStringType) = pstr1 ⊻ pstr2

# Shift to the right and truncate the first encoded Pauli string. Just a utility function.
_paulishiftright(pstr::PauliStringType) = pstr >> 2

# Computing bit shift index from Pauli site index
# this is is the amount we need to shift to get to the target Pauli
_bitshiftfromsiteindex(siteindex::Integer) = 2 * (siteindex - 1)

# a site is represented by two bits
# using Bits.jl implementation of mask
_paulimask(::Type{T}, n_sites) where T = mask(T, 2 * n_sites)

_pauliwindowmask(::Type{T}, index1::Integer, index2::Integer) where T = _paulimask(T, index2 - index1 + 1) << _bitshiftfromsiteindex(index1)

# This function extracts the Pauli at position `index` from the integer Pauli string.
function _getpaulibits(pstr::PauliStringType, index::Integer)
    return _getpaulibits(pstr, index, index)
end

# This function extracts the Pauli from `index1` to `index2`.
function _getpaulibits(pstr::PauliStringType, index1::Integer, index2::Integer)
    T = typeof(pstr)

    bitindex = _bitshiftfromsiteindex(index1)

    # shift to the right
    shifted_pstr = (pstr >> bitindex)

    # creates all 1s mask of length n bits
    # AND to get the first n bits
    return shifted_pstr & _paulimask(T, index2 - index1 + 1)
end


# This function sets the Pauli at position `index` in the integer Pauli string to `target_pauli`.
function _setpaulibits(pstr::PauliStringType, target_pauli::PauliType, index::Integer)
    return _setpaulibits(pstr, target_pauli, index, index)
end


# This function sets the Pauli from `index1` to `index2` to `target_pstr`.
function _setpaulibits(pstr::PauliStringType, target_pstr::PauliStringType, index1::Integer, index2::Integer)
    T = typeof(pstr)

    bitindex = _bitshiftfromsiteindex(index1)

    window_mask = _pauliwindowmask(T, index1, index2)

    # set bits to target pstr
    return (pstr & ~window_mask) | (T(target_pstr) << bitindex)
end


# This function packs the Paulis at the bit shifts `shifts` into an `Int`, the first Pauli in the lowest two bits.
# It is `getpauli(pstr, qinds)` without checks, with the shifts precomputed by `_bitshiftfromsiteindex`.
@inline function _gatherpaulis(pstr::PauliStringType, shifts)
    paulis = 0
    for (ii, shift) in enumerate(shifts)
        # a Pauli starts at an even bit, so both its bits lie in the 64-bit word that holds `shift`
        pauli = (PropagationBase._wordat(pstr, shift) >> (shift & 63)) & 3
        paulis |= Int(pauli) << (2 * (ii - 1))
    end
    return paulis
end


# This mask helps us to parallelize the bit operations over all qubits.
@generated function alternatingmask(pstr::T) where {T<:PauliStringType}
    # define our super bit mask looking like ....1010101.

    # length is the number of bits in the integer
    n_bits = min(bitsize(pstr), 8_300_000)  # same bit limit as in `getinttype`, i.e. 4.15 Million qubits.
    mask = zero(T)
    for ii in 0:(n_bits-1)
        if ii % 2 == 0
            mask = mask | (T(1) << ii)
        end
    end
    return mask
end


# The moves that take the Pauli on every site `i` to site `perm[i]`: masks of the sites that move by the same distance, each with that distance in bits.
# A translation of a periodic lattice needs only a few of them, whatever the number of sites.
function _sitemoves(::Type{TT}, perm) where {TT<:PauliStringType}
    masks = Dict{Int,TT}()
    for (site, target) in enumerate(perm)
        shift = 2 * (target - site)
        masks[shift] = get(masks, shift, zero(TT)) | _pauliwindowmask(TT, site, site)
    end
    return [(mask, shift) for (shift, mask) in masks]
end

# This function moves the Paulis of the integer Pauli string by the moves of `_sitemoves`.
function _permutesites(pstr::PauliStringType, moves)
    permuted = zero(pstr)
    for (mask, shift) in moves
        paulis = pstr & mask
        permuted |= if shift >= 0
            paulis << shift
        else
            paulis >> -shift
        end
    end
    return permuted
end
