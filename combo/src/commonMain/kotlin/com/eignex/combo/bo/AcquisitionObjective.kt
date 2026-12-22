package com.eignex.combo.bo

import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.FeatureEncoder
import com.eignex.combo.decisions.NumericDomain
import com.eignex.combo.decisions.assignmentKey
import com.eignex.combo.decisions.unframed
import com.eignex.combo.search.WitnessValidator
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.objective.BatchObjective
import com.eignex.klause.solver.objective.SelectiveObjective
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.Vector
import com.eignex.util.numbers.BigFraction
import com.eignex.util.numbers.fitsLong
import kotlin.random.Random

// A box has no discrete columns or constraints and all coordinates are binary64.
private class BoxKey(sample: Sample) {
    val values = sample.reals.also { x -> for (i in x.indices) if (x[i] == 0.0) x[i] = 0.0 }
    private val hash = values.contentHashCode()
    override fun equals(other: Any?) = other is BoxKey && values.contentEquals(other.values)
    override fun hashCode() = hash
}

// One memo per frozen acquisition. In particular, Klause's scalar confirmation of a batch
// score neither consumes another evaluation nor draws another value on a stochastic plateau.
internal class AcquisitionObjective(
    private val projection: FeatureEncoder<Vector>,
    private val acquisition: Acquisition,
    private val request: AcquisitionRequest,
    private val validator: WitnessValidator,
    private val box: List<NumericDomain>?,
    override val batchLimit: Int,
    var limit: Int,
) : BatchObjective, SelectiveObjective {
    private val excluded = request.excluded.mapTo(mutableSetOf(), ::key)
    private val costs = HashMap<Any, Double>(minOf(limit, 1024))
    private val unitBox = box?.all { it.min == 0.0 && it.max == 1.0 } == true
    val evaluations get() = costs.size
    var attempts = 0
        private set

    private fun key(sample: Sample): Any = if (box == null) sample.assignmentKey() else BoxKey(sample)

    // CBLS move snapshots can carry plain doubles. Give each binary64 its exact rational
    // value before the original-source check. Never round an existing exact coordinate.
    private fun source(sample: Sample): Sample {
        if (sample.numRealVars > 0 && sample.exactReals == null &&
            sample.symbolicReals == null && sample.algebraicReals == null
        ) {
            val x = sample.reals
            return Sample(
                sample.bools,
                if (sample.exactInts?.any { !it.fitsLong() } == true) longArrayOf() else sample.ints,
                x,
                exactReals = x.map { requireNotNull(BigFraction.ofDouble(it)) },
                exactInts = sample.exactInts,
            )
        }
        return if (request.context.hasRealValues) sample.unframed() else sample
    }

    private fun valid(sample: Sample) = validator.valid(sample) && projection.space.matches(sample, request.context)

    override fun admits(sample: Sample) = excluded.isEmpty() || key(sample) !in excluded

    override fun evaluate(sample: Sample): Double =
        costs[key(sample)] ?: DoubleArray(1).also { evaluateBatch(listOf(sample), it) }[0]

    override fun evaluateBatch(samples: List<Sample>, scores: DoubleArray) {
        attempts += samples.size
        val keys = samples.map(::key)
        val fresh = LinkedHashMap<Any, DoubleArray>(samples.size)
        for (i in samples.indices) {
            if (costs.size + fresh.size >= limit) break
            val key = keys[i]
            if (key in costs || key in fresh) continue
            if (box != null) {
                val x = (key as BoxKey).values
                // ofRows copies the coordinates into its own matrix storage.
                fresh[key] = if (unitBox) x else DoubleArray(box.size) { j ->
                    (x[j] - box[j].min) / (box[j].max - box[j].min)
                }
            } else {
                // Engines may probe infeasible states. Never feed one to a user encoder.
                val sample = source(samples[i])
                if (valid(sample)) {
                    fresh[key] = projection.encode(DecisionSample(sample), request.context).toDoubleArray()
                }
            }
        }
        for (rows in fresh.entries.chunked(batchLimit)) {
            val values = acquisition.evaluate(DenseMatrix.ofRows(Array(rows.size) { rows[it].value }))
            require(values.size == rows.size)
            for (i in rows.indices) {
                require(values[i].isFinite()) { "acquisition returned a nonfinite score" }
                costs[rows[i].key] = -values[i]
            }
        }
        for (i in keys.indices) scores[i] = costs[keys[i]] ?: Double.POSITIVE_INFINITY
    }

    fun rank(seeds: List<Sample>, tieRandom: Random?): List<Sample> {
        val distinct = seeds.distinctBy(::key)
        val scores = DoubleArray(distinct.size)
        evaluateBatch(distinct, scores)
        val scored = distinct.indices.filter { scores[it].isFinite() }
        val ordered = if (tieRandom == null) scored else scored.shuffled(tieRandom)
        return ordered.sortedBy { scores[it] }.map { distinct[it] }
    }

    // Only initial witnesses and reported incumbents reach this boundary, never speculative moves.
    fun checked(sample: Sample): DecisionSample? {
        if (!admits(sample) || key(sample) !in costs) return null
        val original = source(sample)
        return if (valid(original)) DecisionSample(original) else null
    }
}
