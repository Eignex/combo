package com.eignex.combo.bo

import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.FeatureEncoder
import com.eignex.combo.decisions.NumericDomain
import com.eignex.combo.decisions.Scale
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.WitnessTermination
import com.eignex.combo.shared.WitnessValidator
import com.eignex.klause.solver.Sample
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.Vector
import com.eignex.util.numbers.BigFraction
import kotlin.random.Random

/** Candidate generation for independent continuous variables. */
enum class BoxSearchStrategy {
    /** Independent uniform samples in the unit cube. */
    Uniform,

    /** Refine several promising candidates together with adaptive local moves. */
    Multistart,

    /** Perturb a population using attraction, repulsion and random restarts. */
    Population,
}

/**
 * Opt-in acquisition search for unconstrained linear real boxes. All other requests
 * delegate to [fallback] before consuming any randomness. Single-threaded, like the study.
 * A search budget counts distinct scored rows, including historical guides. General
 * search retains its own budget. Every returned point passes the original source check.
 *
 * @param projection Standard search transform or a custom encoder requiring general search.
 * @param strategy How to generate fresh points after initialization.
 * @param evaluations Maximum number of distinct dense scores per call.
 * @param batchSize Maximum rows in a single dense scoring call.
 * @param populationSize Number of members in the population strategy.
 * @param fallback General acquisition optimizer, also used for unrecognized acquisitions.
 */
class BoxAcquisitionOptimizer(
    private val projection: FeatureEncoder<Vector>,
    private val strategy: BoxSearchStrategy = BoxSearchStrategy.Multistart,
    private val evaluations: Int = 448,
    private val batchSize: Int = 64,
    private val populationSize: Int = 32,
    private val fallback: AcquisitionOptimizer = LocalAndRandomSearch(
        projection,
        HybridDescentSession.klause(projection.space, candidateBatchSize = 64, poolCapacity = 256),
    ),
) : AcquisitionOptimizer {
    private val domains = boxDomains(projection)
    private val validator = WitnessValidator(projection.space)

    /** First reason for general search in the latest call, or null for a dense search. */
    var lastFallbackReason: String? = null
        private set

    /** Proposed dense rows, including repeats and historical guides, in the latest call. */
    var lastAttempts: Int = 0
        private set

    init {
        require(evaluations in 1..Int.MAX_VALUE / 8 && batchSize > 0 && populationSize > 0)
    }

    override fun maximize(acquisition: Acquisition, request: AcquisitionRequest, random: Random): CandidateSelection {
        lastAttempts = 0
        val box = domains
        lastFallbackReason = when {
            box == null -> "unsupported space or encoder"
            request.context !== Context.Empty -> "context"
            acquisition !is PointwiseAcquisition -> "order-dependent or unknown acquisition"
            (request.excluded.asSequence() + request.anchors.asSequence()).any { !it.representable(box) } ->
                "non-binary or incompatible coordinates"
            else -> null
        }
        if (lastFallbackReason != null || box == null) return fallback.maximize(acquisition, request, random)
        val run = BoxRun(box, acquisition, request, random, evaluations, batchSize)
        run.search(strategy, populationSize)
        lastAttempts = run.attempts
        return run.select(projection, validator)
    }
}

// Native problems have an empty definition even when constrained. Only accept a
// complete schema mapping whose source problem is exactly the declared box.
private fun boxDomains(projection: FeatureEncoder<Vector>): List<NumericDomain>? {
    if (projection !is SearchTransform) return null
    val space = projection.space
    val problem = space.problem
    val handles = space.coordinates.realHandles
    val d = problem.numRealVars
    if (space.coordinates.schema == null || d == 0 || d != projection.featureSize ||
        problem.numFactors != 0 || handles.size != d || space.numericDomains.size != d ||
        space.contextFloats.isNotEmpty() || space.activeConditions.isNotEmpty() ||
        space.definition.variables.size != d || space.definition.constraints.isNotEmpty() ||
        space.definition.spaces.isNotEmpty() || space.definition.optionalSpaces.isNotEmpty()
    ) return null
    return List(d) { id ->
        val domain = space.numericDomains[handles[id]?.name] ?: return null
        if (domain.scale != Scale.Linear || domain.min >= domain.max ||
            !(domain.max - domain.min).isFinite() ||
            domain.min != problem.realLower[id] || domain.max != problem.realUpper[id]
        ) return null
        domain
    }
}

private fun Sample.representable(box: List<NumericDomain>): Boolean {
    if (numRealVars != box.size || bools.isNotEmpty() || numIntVars != 0 ||
        algebraicReals != null || symbolicReals != null
    ) return false
    val exact = exactReals
    return box.indices.all { id ->
        val x = approximateRealValue(id)
        x in box[id].min..box[id].max && (exact == null || exact[id] == BigFraction.ofDouble(x))
    }
}

// Identity is the decoded binary64 assignment. The enclosing guard rules out
// distinct exact coordinates that share one floating-point projection.
private class BoxPoint(val source: DoubleArray) {
    init {
        for (i in source.indices) if (source[i] == 0.0) source[i] = 0.0
    }

    override fun equals(other: Any?) = other is BoxPoint && source.contentEquals(other.source)
    override fun hashCode() = source.contentHashCode()
}

private class Member(val point: BoxPoint, val units: DoubleArray) {
    var score = Double.NEGATIVE_INFINITY
}

private class BoxRun(
    private val box: List<NumericDomain>,
    private val acquisition: Acquisition,
    private val request: AcquisitionRequest,
    private val random: Random,
    private val budget: Int,
    private val batchSize: Int,
) {
    private val excluded = request.excluded.mapTo(mutableSetOf()) { BoxPoint(it.reals) }
    private val seen = mutableMapOf<BoxPoint, Member>()
    private val history = mutableListOf<Member>()
    private val pending = mutableListOf<Member>()
    private val remaining get() = budget - seen.size
    var attempts = 0
        private set

    private fun offer(source: DoubleArray): Member? {
        attempts++
        val key = BoxPoint(source)
        seen[key]?.let { return it }
        if (remaining == 0) return null
        // Normalize after rounding into the physical domain, exactly as SearchTransform does.
        val units = DoubleArray(box.size) { i -> (source[i] - box[i].min) / (box[i].max - box[i].min) }
        val member = Member(key, units)
        seen[key] = member
        pending.add(member)
        return member
    }

    private fun propose(units: DoubleArray): Member? =
        offer(DoubleArray(box.size) { i -> box[i].fromUnit(units[i]) })

    private fun uniform() = DoubleArray(box.size) { random.nextDouble() }

    private fun score() {
        for (batch in pending.chunked(batchSize)) {
            val values = acquisition.evaluate(DenseMatrix.ofRows(Array(batch.size) { batch[it].units }))
            require(values.size == batch.size)
            batch.forEachIndexed { i, member ->
                require(values[i].isFinite()) { "acquisition returned a nonfinite score" }
                member.score = values[i]
            }
        }
        history.addAll(pending)
        pending.clear()
    }

    fun search(strategy: BoxSearchStrategy, populationSize: Int) {
        // Reserve room for fresh proposals even when all observations are excluded.
        for (anchor in request.anchors.take(budget / 2)) offer(anchor.reals)
        val initial = minOf(remaining, if (strategy == BoxSearchStrategy.Population) populationSize else 64)
        repeat(initial) {
            val units = if (strategy != BoxSearchStrategy.Uniform && random.nextInt(4) == 0) {
                DoubleArray(box.size) { if (random.nextBoolean()) 1.0 else 0.0 }
            } else {
                uniform()
            }
            propose(units)
        }
        score()
        val ranked = history.shuffled(random).sortedByDescending { it.score }
        val walks = ranked.take(if (strategy == BoxSearchStrategy.Population) populationSize else 4).map { Walk(it) }
        // Tiny intervals may have fewer representable values than the score budget.
        while (remaining > 0 && attempts < budget * 4) {
            when (strategy) {
                BoxSearchStrategy.Uniform -> repeat(minOf(remaining, batchSize)) { propose(uniform()) }
                BoxSearchStrategy.Multistart -> refine(walks)
                BoxSearchStrategy.Population -> evolve(walks)
            }
            score()
        }
    }

    private fun refine(walks: List<Walk>) {
        val moves = walks.map { walk ->
            val x = walk.current.units
            List(minOf(12, remaining)) { index ->
                if (walk.stalled >= 5) {
                    propose(uniform())
                } else if (index % 2 == 0 && history.size > 1) {
                    val peer = history.random(random).units
                    val weight = if (index == 0) 0.5 else random.nextDouble()
                    propose(DoubleArray(x.size) { j -> x[j] + weight * (peer[j] - x[j]) })
                } else {
                    val j = random.nextInt(x.size)
                    val moved = x.copyOf()
                    moved[j] = (x[j] + random.nextDouble(-walk.radius, walk.radius)).coerceIn(0.0, 1.0)
                    propose(moved)
                }
            }.filterNotNull()
        }
        score()
        walks.forEachIndexed { i, walk ->
            val next = moves[i].shuffled(random).maxByOrNull { it.score }
            if (next != null) walk.update(next)
        }
    }

    private fun evolve(walks: List<Walk>) {
        val moves = walks.map { walk ->
            if (remaining == 0) return@map null
            if (walk.stalled >= 5) return@map propose(uniform())
            val x = walk.current.units
            val peer = walks.random(random).current
            val pull = if (peer.score > walk.current.score) random.nextDouble() else -0.15
            val scale = walk.radius / kotlin.math.sqrt(x.size.toDouble())
            propose(
                DoubleArray(x.size) { j ->
                    (x[j] + pull * (peer.units[j] - x[j]) + random.nextDouble(-scale, scale)).coerceIn(0.0, 1.0)
                },
            )
        }
        score()
        moves.forEachIndexed { i, move -> if (move != null) walks[i].update(move) }
    }

    fun select(projection: FeatureEncoder<Vector>, validator: WitnessValidator): CandidateSelection {
        val eligible = history.filter { it.point !in excluded }.toMutableList()
        while (eligible.isNotEmpty()) {
            val high = eligible.maxOf { it.score }
            val winner = eligible.filter { it.score == high }.random(random)
            val source = winner.point.source
            val sample = Sample(
                booleanArrayOf(),
                longArrayOf(),
                source,
                exactReals = source.map { requireNotNull(BigFraction.ofDouble(it)) },
            )
            val decision = DecisionSample(sample)
            if (validator.valid(sample) && projection.space.matches(sample, request.context) &&
                projection.encode(decision).toDoubleArray().contentEquals(winner.units)
            ) {
                return CandidateSelection(decision, WitnessTermination.CountReached, seen.size)
            }
            eligible.remove(winner)
        }
        return CandidateSelection(null, WitnessTermination.BudgetExhausted, seen.size)
    }

    private class Walk(var current: Member) {
        var stalled = 0
        var radius = 0.25
        private var improvements = 0

        fun update(next: Member) {
            when {
                stalled >= 5 -> {
                    current = next
                    radius = 0.25
                    stalled = 0
                }
                next.score > current.score -> {
                    current = next
                    stalled = 0
                    if (++improvements >= 3) {
                        radius = minOf(0.5, 2 * radius)
                        improvements = 0
                    }
                }
                else -> {
                    if (next.score == current.score) current = next
                    improvements = 0
                    stalled++
                    if (stalled % 2 == 0) radius = maxOf(0.005, radius / 2)
                }
            }
        }
    }
}
