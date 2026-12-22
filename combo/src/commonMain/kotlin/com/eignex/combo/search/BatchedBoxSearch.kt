package com.eignex.combo.search

import com.eignex.klause.localsearch.LocalSearchParams
import com.eignex.klause.localsearch.LocalSearchSolver
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.objective.BatchObjective
import com.eignex.klause.util.ExecutionControl
import kotlin.random.Random

// Identity is the decoded binary64 assignment. Canonicalize signed zero before hashing.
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

/**
 * One run of heuristic maximization over a continuous box. The caller supplies the
 * coordinate mapping and a pointwise batch objective. Rows are borrowed read-only.
 * Decoded coordinates define identity, including on narrow floating-point intervals.
 * No feasibility proofs or objective bounds are inferred from the scores.
 */
internal class BatchedBoxSearch(
    private val dimensions: Int,
    private val decode: AxisMap,
    private val encode: AxisMap,
    private val evaluate: (Array<DoubleArray>) -> DoubleArray,
    private val random: Random,
    private val budget: Int,
    private val batchSize: Int,
) {
    fun interface AxisMap {
        operator fun invoke(axis: Int, value: Double): Double
    }

    enum class Method { Uniform, Multistart, Population }

    val evaluations get() = seen.size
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
        // Normalize after rounding into the physical domain, before scoring.
        val units = DoubleArray(dimensions) { i -> encode(i, source[i]) }
        val member = Member(key, units)
        seen[key] = member
        pending.add(member)
        return member
    }

    private fun propose(units: DoubleArray): Member? =
        offer(DoubleArray(dimensions) { i -> decode(i, units[i]) })

    private fun uniform() = DoubleArray(dimensions) { random.nextDouble() }

    private fun score() {
        for (batch in pending.chunked(batchSize)) {
            val values = evaluate(Array(batch.size) { batch[it].units })
            require(values.size == batch.size)
            batch.forEachIndexed { i, member ->
                require(values[i].isFinite()) { "objective returned a nonfinite score" }
                member.score = values[i]
            }
        }
        history.addAll(pending)
        pending.clear()
    }

    private fun initialize(count: Int, corners: Boolean) {
        val initial = minOf(remaining, count)
        repeat(initial) {
            val units = if (corners && random.nextInt(4) == 0) {
                DoubleArray(dimensions) { if (random.nextBoolean()) 1.0 else 0.0 }
            } else {
                uniform()
            }
            propose(units)
        }
        score()
    }

    // The acquisition is frozen for this call. Reuse its first score for every repeated
    // assignment, including Klause's scalar confirmations. Only fresh rows spend budget.
    fun searchSeeded(solver: LocalSearchSolver) {
        initialize(64, corners = true)
        if (remaining == 0) return
        val start = history.shuffled(random).maxBy { it.score }
        val objective = object : BatchObjective {
            override val batchLimit = batchSize

            override fun evaluate(sample: Sample): Double {
                val member = offer(sample.reals) ?: return Double.POSITIVE_INFINITY
                if (pending.isNotEmpty()) score()
                return -member.score
            }

            override fun evaluateBatch(samples: List<Sample>, scores: DoubleArray) {
                val members = samples.map { offer(it.reals) }
                if (pending.isNotEmpty()) score()
                for (i in members.indices) scores[i] = members[i]?.score?.unaryMinus() ?: Double.POSITIVE_INFINITY
            }
        }
        // The last scan can be interrupted. select() considers all scored rows, including
        // uncommitted neighbors, and independently validates the best non-excluded point.
        solver.minimize(
            objective,
            LocalSearchParams(
                randomSeed = random.nextLong(),
                initialAssignment = Sample(booleanArrayOf(), longArrayOf(), start.point.source),
                maxFlips = budget.toLong(),
                cancellation = ExecutionControl { remaining == 0 || attempts >= budget * 4 },
            ),
        )
    }

    fun search(strategy: Method, populationSize: Int, anchors: Sequence<DoubleArray>) {
        // Reserve room for fresh proposals even when all observations are excluded.
        for (anchor in anchors.take(budget / 2)) offer(anchor.copyOf())
        initialize(if (strategy == Method.Population) populationSize else 64, strategy != Method.Uniform)
        val ranked = history.shuffled(random).sortedByDescending { it.score }
        val walks = ranked.take(if (strategy == Method.Population) populationSize else 4).map { Walk(it) }
        // Tiny intervals may have fewer representable values than the score budget.
        while (remaining > 0 && attempts < budget * 4) {
            when (strategy) {
                Method.Uniform -> {
                    repeat(minOf(remaining, batchSize)) { propose(uniform()) }
                    score()
                }
                Method.Multistart -> refine(walks)
                Method.Population -> evolve(walks)
            }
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

    /** Guides remain available during search even if they cannot be returned. */
    fun <T : Any> select(exclusions: Sequence<DoubleArray>, accept: (DoubleArray, DoubleArray) -> T?): T? {
        val excluded = exclusions.mapTo(mutableSetOf()) { BoxPoint(it.copyOf()) }
        val eligible = history.filterTo(mutableListOf()) { it.point !in excluded }
        while (eligible.isNotEmpty()) {
            val high = eligible.maxOf { it.score }
            val winner = eligible.filter { it.score == high }.random(random)
            accept(winner.point.source, winner.units)?.let { return it }
            eligible.remove(winner)
        }
        return null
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
