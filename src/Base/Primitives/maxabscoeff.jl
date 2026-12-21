"""
    maxabscoeff(term_sum::AbstractTermSum; thread=true)
    maxabscoeff(prop_cache::AbstractPropagationCache; thread=true)

Return the largest absolute coefficient in `term_sum`, or in the active view of `prop_cache`.
"""
maxabscoeff(thing::Union{AbstractTermSum,AbstractPropagationCache}; thread::Bool=true) =
    mapreducecoeffs(coefficient -> abs(tonumber(coefficient)), max, thing;
        neutral=zero(real(numcoefftype(thing))), thread)


"""
    topkabscoeff(term_sum::AbstractTermSum, k; rtol=0.05, thread=true)
    topkabscoeff(prop_cache::AbstractPropagationCache, k; rtol=0.05, thread=true)

A threshold `t` such that about `k` active coefficients satisfy `abs(coeff) >= t`, within `rtol * k` of `k` up to ties.
It is found by radix select on the bits of the magnitudes, never by sorting: a pass counts them into 65536
buckets, and the bucket holding the `k`-th largest is split by further passes on the next 16 bits until keeping
or dropping it lands within `rtol * k` of `k`, at most four passes in all. `rtol=0` is exact up to ties:
coefficients of equal magnitude are kept or dropped together, whichever count is closer to `k`.
Returns zero when there are at most `(1 + rtol) * k` terms, which keeps them all.
"""
function topkabscoeff(thing::Union{AbstractTermSum,AbstractPropagationCache}, k::Integer; rtol::Real=0.05, thread::Bool=true)
    k >= 1 || throw(ArgumentError("k must be at least 1, got $k"))
    rtol >= 0 || throw(ArgumentError("rtol must be non-negative, got $rtol"))
    length(thing) <= (1 + rtol) * k && return 0.0

    prefix = UInt64(0)   # the bits above `shift + 16` of the bucket being split
    above = 0            # terms in buckets above the one being split
    for shift in (48, 32, 16, 0)
        counts = _magnitudehistogram(StorageType(thing), thing, prefix, shift, thread)
        for key in (length(counts)-1):-1:0
            with = above + counts[key+1]
            if with < k
                above = with
                continue
            end
            # the whole cutoff bucket is kept or dropped, whichever lands closer to k (ties keep it), once
            # that lands within the tolerance; after the last pass the bucket is a genuine tie
            keep_error = with - k
            drop_error = k - above
            if min(keep_error, drop_error) <= rtol * k || shift == 0
                edge = keep_error <= drop_error ? key : key + 1
                return reinterpret(Float64, ((prefix << 16) + UInt64(edge)) << shift)
            end
            prefix = (prefix << 16) | UInt64(key)
            break
        end
    end
    return 0.0   # unreachable: the bucket being split always holds at least k - above terms
end

# the bits of a non-negative float are monotone in its value
_magnitudebits(coefficient) = reinterpret(UInt64, Float64(abs(tonumber(coefficient))))

# every storage but a multi sum counts its own coefficients
_magnitudehistogram(::StorageType, thing, prefix::UInt64, shift::Int, thread::Bool) =
    _countmagnitudes(coefficients(thing), prefix, shift, thread)

# a multi sum counts each zone on the zone's own thread, with no tasks inside a zone, and adds the histograms
function _magnitudehistogram(::MultiSumStorage, thing, prefix::UInt64, shift::Int, thread::Bool)
    count_zone(zone) = _magnitudehistogram(StorageType(zone), zone, prefix, shift, false)
    return sum(_zonevalues(count_zone, Vector{Int}, thing, thread))
end

# Counts the coefficients whose magnitude bits above `shift + 16` equal `prefix` into 2^16 buckets by the
# 16 bits at `shift`. The bits above are compared under a mask, which is zero on the first pass, and the digit is
# shifted modulo 64, which keeps Julia's check for shifts of 64 bits or more out of the loop.
function _countmagnitudes(coeffs, prefix::UInt64, shift::Int, thread::Bool)
    prefix_mask = typemax(UInt64) << (shift + 16)
    prefix_bits = prefix << (shift + 16)
    function count_into!(counts, coefficients)
        @inbounds for coefficient in coefficients
            bits = _magnitudebits(coefficient)
            if bits & prefix_mask == prefix_bits
                counts[Int((bits>>(shift&63))&0xFFFF)+1] += 1
            end
        end
        return counts
    end

    # dictionary values are iterated by one task
    if !(coeffs isa AbstractArray)
        return count_into!(zeros(Int, 2^16), coeffs)
    end

    # ponytail: CPU only; a GPU array needs an AK/atomic histogram or a host copy
    _iscpuarray(coeffs) || throw(ArgumentError("topkabscoeff is only supported for CPU arrays, got $(typeof(coeffs))"))
    task_partitioner, n_tasks = _preparetasks(length(coeffs), thread)
    counts = zeros(Int, 2^16, n_tasks)
    count_chunk!(task_id) = count_into!(view(counts, :, task_id), view(coeffs, task_partitioner[task_id]))
    _eachtask(count_chunk!, n_tasks)
    return vec(sum(counts; dims=2))
end


# The threshold at which `keptat(threshold)`, a term sum or cache truncated at that threshold, keeps between `budget` and
# 15% more terms, first tried at `start`, in at most 12 tries. When a try keeps too many, the next one is at the
# coefficient ranked at the middle of that range among those it kept. When a try keeps too few, the threshold goes down.
# Once tries on both sides are known, the next threshold lies between them. When going down twice adds no term, the
# budget holds without a threshold, at `min_abs_coeff`.
function _searchthreshold(keptat::F, start::Float64, budget, min_abs_coeff; thread::Bool) where {F}
    fewest = budget
    most = 1.15 * budget
    # the middle of that range, on a logarithmic scale
    target = sqrt(fewest * most)
    # the highest threshold known to keep too many terms and the lowest known to keep too few, with their counts
    too_many = (threshold=0.0, n_kept=0)
    too_few = (threshold=Inf, n_kept=0)
    n_unchanged = 0
    threshold = start
    for _ in 1:12
        kept = keptat(threshold)
        n_kept = length(kept)
        if fewest <= n_kept <= most
            return threshold
        elseif n_kept > most
            too_many = (; threshold, n_kept)
        elseif threshold <= min_abs_coeff
            return min_abs_coeff
        else
            # the steps down in a row that added no term
            n_unchanged = if n_kept > 0 && n_kept == too_few.n_kept
                n_unchanged + 1
            else
                0
            end
            if n_unchanged == 2
                return min_abs_coeff
            end
            too_few = (; threshold, n_kept)
        end

        next_threshold = if too_many.threshold > 0 && isfinite(too_few.threshold)
            # the two are too close to tell apart
            if too_few.threshold < 1.02 * too_many.threshold
                break
            end
            _thresholdbetween(too_many, too_few, target)
        elseif too_many.n_kept > 0
            # the coefficient ranked at the target among those this try kept
            max(1.01 * threshold, topkabscoeff(kept, round(Int, target); rtol=0.0, thread))
        else
            # lower by the shortfall, 2 to 8 times, and 64 times when the last step added nothing
            factor = if n_unchanged > 0
                64.0
            else
                clamp(target / max(n_kept, 1), 2.0, 8.0)
            end
            threshold / factor
        end
        threshold = max(next_threshold, min_abs_coeff)
    end
    # the count jumps across the budget between two close thresholds, or the tries ran out: the lower threshold, unless
    # it keeps more than twice the most terms allowed and a higher threshold is known
    if too_many.n_kept > 0 && (too_many.n_kept <= 2 * most || !isfinite(too_few.threshold))
        return too_many.threshold
    end
    return too_few.threshold
end

# A threshold between one that keeps too many terms and a higher one that keeps too few, where the count would reach
# `target` if it were a power of the threshold.
function _thresholdbetween(too_many, too_few, target)
    log_low = log(too_many.threshold)
    log_high = log(too_few.threshold)
    # the power of the threshold through the counts at both ends, and where it reaches the target
    exponent = log(max(too_few.n_kept, 1) / too_many.n_kept) / (log_high - log_low)
    log_guess = log_low + log(target / too_many.n_kept) / exponent
    # within the middle 80% of the interval, on a logarithmic scale
    margin = 0.1 * (log_high - log_low)
    return exp(clamp(log_guess, log_low + margin, log_high - margin))
end
