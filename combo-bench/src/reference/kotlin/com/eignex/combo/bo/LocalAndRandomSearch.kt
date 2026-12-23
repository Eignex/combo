package com.eignex.combo.bo

import com.eignex.combo.decisions.AssignmentKey
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.FeatureEncoder
import com.eignex.combo.decisions.assignmentKey
import com.eignex.combo.search.WitnessValidator
import com.eignex.combo.shared.WitnessRequest
import com.eignex.combo.shared.WitnessSearch
import com.eignex.combo.shared.WitnessTermination
import com.eignex.klause.solver.Sample
import com.eignex.util.linalg.DenseVector
import kotlin.random.Random

private class ScoredPoint(val sample: Sample, val key: AssignmentKey, val score: Double)

// Retain insertion order within each discrete assignment. Selecting an index in the
// view consumes exactly the same random draw as filtering all explored points.
private class InterpolationIndex {
    private val groups = mutableMapOf<Pair<List<Boolean>, List<String>>, MutableList<Sample>>()
    private val positions = mutableMapOf<AssignmentKey, Int>()

    fun add(key: AssignmentKey, sample: Sample) {
        val group = groups.getOrPut(key.bools to key.ints) { mutableListOf() }
        positions[key] = group.size
        group.add(sample)
    }

    fun peers(key: AssignmentKey): List<Sample> {
        val group = groups[key.bools to key.ints] ?: return emptyList()
        val skip = positions.getValue(key)
        return object : AbstractList<Sample>() {
            override val size get() = group.size - 1
            override fun get(index: Int): Sample = group[if (index < skip) index else index + 1]
        }
    }
}

/**
 * Random initialization followed by score-guided feasible neighborhood search.
 * Every accepted neighbor is checked against the original Klause problem. Integer and Boolean
 * moves may invoke bounded solver repair; real moves are independently checked before scoring.
 *
 * @property projection Model feature encoder; no constraints are rewritten into model coordinates.
 * @property witnesses Batch feasible initialization provider.
 * @property candidateCount Requested initial candidate count.
 * @property maxAttempts Initialization proposal allowance.
 * @property localSteps Number of successive neighborhood searches.
 * @property neighbors Number of attempted neighbors per local step.
 * @property tieBreak Ordering of exactly equal acquisition scores.
 * @property localPolicy Multi-start, plateau, and adaptive-radius limits.
 */
class LocalAndRandomSearch(
    val projection: FeatureEncoder<com.eignex.util.linalg.Vector>,
    val witnesses: WitnessSearch,
    val candidateCount: Int = 64,
    val maxAttempts: Int = 128,
    val localSteps: Int = 8,
    val neighbors: Int = 12,
    val tieBreak: AcquisitionTieBreak = AcquisitionTieBreak.Random,
    val localPolicy: LocalSearchPolicy = LocalSearchPolicy(),
) : AcquisitionOptimizer {
    private val space = projection.space
    private val validator = WitnessValidator(space)
    private val neighborhood = FeasibleNeighborhood(space, validator)
    init {
        require(candidateCount > 0 && maxAttempts >= 0 && localSteps >= 0 && neighbors > 0)
    }

    override fun maximize(acquisition: Acquisition, request: AcquisitionRequest, random: Random): CandidateSelection {
        val assumptions = space.discreteAssumptionsFor(request.context)
        val excluded = request.excluded.map { it.assignmentKey() }.toSet()
        val anchors = request.anchors.filter { space.matches(it, request.context) && validator.valid(it) }
        val generated = witnesses.witnesses(
            WitnessRequest(
                candidateCount,
                assumptions,
                anchors = anchors.take(candidateCount),
                exclude = request.excluded,
                maxAttempts = maxAttempts,
                context = request.context,
            ),
            random,
        )
        val peers = if (space.coordinates.realHandles.isEmpty()) null else InterpolationIndex()
        val scored = linkedMapOf<AssignmentKey, ScoredPoint>()
        var evaluations = 0
        var best: Sample? = null
        var bestScore = Double.NEGATIVE_INFINITY
        var bestTies = 0
        fun evaluate(points: List<Sample>): List<ScoredPoint> {
            val keys = points.map { it.assignmentKey() }
            val distinct = mutableSetOf<AssignmentKey>()
            val valid = points.indices.filter { i ->
                val key = keys[i]
                distinct.add(key) && key !in scored && space.matches(points[i], request.context) &&
                    validator.valid(points[i])
            }
            if (valid.isEmpty()) return keys.mapNotNull { scored[it] }
            val rows = valid.map { i ->
                DenseVector.of(projection.encode(DecisionSample(points[i]), request.context).toDoubleArray())
            }
            val scores = acquisition.evaluate(featureRows(rows, projection.featureSize))
            require(scores.size == valid.size)
            evaluations += valid.size
            valid.forEachIndexed { i, index ->
                val point = points[index]
                val key = keys[index]
                require(scores[i].isFinite()) { "acquisition returned a nonfinite score" }
                scored[key] = ScoredPoint(point, key, scores[i])
                peers?.add(key, point)
                if (key in excluded) return@forEachIndexed
                if (best == null || scores[i] > bestScore) {
                    best = point
                    bestScore = scores[i]
                    bestTies = 1
                } else if (scores[i] == bestScore && tieBreak == AcquisitionTieBreak.Random) {
                    bestTies++
                    if (random.nextInt(bestTies) == 0) best = point
                }
            }
            return keys.mapNotNull { scored[it] }
        }
        evaluate(anchors + generated.witnesses)
        if (localSteps > 0) {
            val initial = if (tieBreak == AcquisitionTieBreak.Random) {
                scored.values.shuffled(
                    random,
                )
            } else {
                scored.values.toList()
            }
            val starters = initial.sortedByDescending { it.score }.take(localPolicy.starts)
            for (start in starters) {
                var current = start
                val schedule = LocalSearchSchedule(localPolicy)
                val visited = mutableSetOf(current.key)
                for (step in 0 until localSteps) {
                    val proposals = neighborhood.around(
                        current.sample,
                        assumptions,
                        random,
                        schedule.radius,
                        neighbors,
                        peers?.peers(current.key).orEmpty(),
                        request.context,
                    )
                    val available = evaluate(proposals).filter { it.key !in visited }
                    val ordered = if (tieBreak == AcquisitionTieBreak.Random) available.shuffled(random) else available
                    val next = ordered.maxByOrNull { it.score }
                    val improved = next != null && next.score > current.score
                    if (next != null && next.score >= current.score) {
                        current = next
                        visited += next.key
                    }
                    if (!schedule.advance(step, improved)) break
                }
            }
        }
        val termination = if (best == null && generated.termination == WitnessTermination.CountReached) {
            WitnessTermination.BudgetExhausted
        } else {
            generated.termination
        }
        return CandidateSelection(best?.let(::DecisionSample), termination, evaluations)
    }
}
