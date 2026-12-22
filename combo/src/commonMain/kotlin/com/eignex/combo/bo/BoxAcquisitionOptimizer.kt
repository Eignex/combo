package com.eignex.combo.bo

import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.FeatureEncoder
import com.eignex.combo.decisions.NumericDomain
import com.eignex.combo.decisions.Scale
import com.eignex.combo.search.BatchedBoxSearch
import com.eignex.combo.search.WitnessValidator
import com.eignex.combo.search.seededBoxSolver
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.WitnessTermination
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

    /** Run Klause CBLS from the best of up to 64 fresh proposals, with a short real neighborhood. */
    Seeded,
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
    private val seeded by lazy(LazyThreadSafetyMode.NONE) {
        seededBoxSolver(projection.space.problem, checkNotNull(domains))
    }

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
        val run = BatchedBoxSearch(
            dimensions = box.size,
            decode = { i, u -> box[i].fromUnit(u) },
            encode = { i, x -> (x - box[i].min) / (box[i].max - box[i].min) },
            evaluate = { acquisition.evaluate(DenseMatrix.ofRows(it)).toDoubleArray() },
            random = random,
            budget = evaluations,
            batchSize = batchSize,
        )
        val anchors = request.anchors.asSequence().map { it.reals }
        when (strategy) {
            BoxSearchStrategy.Uniform -> run.search(BatchedBoxSearch.Method.Uniform, populationSize, anchors)
            BoxSearchStrategy.Multistart -> run.search(BatchedBoxSearch.Method.Multistart, populationSize, anchors)
            BoxSearchStrategy.Population -> run.search(BatchedBoxSearch.Method.Population, populationSize, anchors)
            BoxSearchStrategy.Seeded -> run.searchSeeded(seeded)
        }
        lastAttempts = run.attempts
        val winner = run.select(request.excluded.asSequence().map { it.reals }) { source, units ->
            val sample = Sample(
                booleanArrayOf(),
                longArrayOf(),
                source,
                exactReals = source.map { requireNotNull(BigFraction.ofDouble(it)) },
            )
            val decision = DecisionSample(sample)
            // Score only canonical encodings. Fail closed if a future transform breaks the round trip.
            if (validator.valid(sample) && projection.space.matches(sample, request.context) &&
                projection.encode(decision).toDoubleArray().contentEquals(units)
            ) decision else null
        }
        val termination = if (winner == null) WitnessTermination.BudgetExhausted else WitnessTermination.CountReached
        return CandidateSelection(winner, termination, run.evaluations)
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
