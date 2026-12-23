package com.eignex.combo.bo

import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.FeatureEncoder
import com.eignex.combo.decisions.NumericDomain
import com.eignex.combo.decisions.conditionedProblem
import com.eignex.combo.search.WitnessValidator
import com.eignex.combo.search.interpolateWitness
import com.eignex.combo.search.seededBoxSolver
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.WitnessBatch
import com.eignex.combo.shared.WitnessRequest
import com.eignex.combo.shared.WitnessSearch
import com.eignex.combo.shared.WitnessTermination
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.localsearch.LocalSearchParams
import com.eignex.klause.localsearch.LocalSearchSolver
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.FactorProjectionProviders
import com.eignex.klause.solver.Sample
import com.eignex.klause.util.ExecutionControl
import com.eignex.util.linalg.DenseVector
import com.eignex.util.linalg.Vector
import kotlin.random.Random

/**
 * Minimize a frozen negative acquisition in Klause. Discrete problems use bounded backtracking.
 * Real and mixed problems use seeded CBLS, with a shorter move source on independent linear boxes.
 *
 * @param projection Original-space feature encoder.
 * @param witnesses Optional seed provider. Otherwise use checked independent draws or feasible Klause witnesses.
 * @param candidateCount Number of initial proposals in addition to history.
 * @param maxAttempts Attempt allowance for witness generation.
 * @param localSteps Refinement budget per start in scans. Zero selects from initialization alone.
 * @param neighbors Target scores per scan, also the box move count.
 * @param tieBreak Tie order of distinct initial seeds.
 * @param starts Maximum number of ranked initial assignments passed to CBLS.
 * @param evaluations Overall distinct acquisition row limit including history and initialization.
 * @param batchSize Maximum rows per call to the acquisition.
 * @param mixedMoves Pair atomic category switches and real moves with a history-guided start on
 * independent nominal and linear real spaces. Intended for use with [mixedGaussianProcess].
 */
class KlauseAcquisitionOptimizer(
    private val projection: FeatureEncoder<Vector>,
    private val witnesses: WitnessSearch? = null,
    private val candidateCount: Int = 64,
    private val maxAttempts: Int = 128,
    private val localSteps: Int = 8,
    private val neighbors: Int = 12,
    private val tieBreak: AcquisitionTieBreak = AcquisitionTieBreak.Random,
    private val starts: Int = 4,
    private val evaluations: Int = candidateCount + localSteps * neighbors * starts,
    private val batchSize: Int = 64,
    mixedMoves: Boolean = false,
) : AcquisitionOptimizer {
    private val space = projection.space
    private val validator = WitnessValidator(space)
    private val domains = boxDomains(projection)
    private val mixed = (projection as? SearchTransform)?.takeIf {
        val def = space.definition
        val coordinates = space.coordinates
        witnesses == null && coordinates.schema != null && space.problem.numRealVars > 0 &&
            coordinates.nominalIndicators.isNotEmpty() && space.problem.numIntVars == 0 &&
            def.variables.size == coordinates.realHandles.size + coordinates.nominalIndicators.size &&
            def.constraints.isEmpty() && def.context.isEmpty() && def.optionalContext.isEmpty() &&
            def.spaces.isEmpty() && def.optionalSpaces.isEmpty() && def.optionalVariables.isEmpty() &&
            def.multiples.isEmpty() && space.activeConditions.isEmpty() &&
            space.numericDomains.values.all { (it.max - it.min).isFinite() }
    }
    private val mixedDomains = if (mixedMoves) mixed?.linearDomains() else null
    private val categories = if (mixedDomains == null) emptyList() else {
        space.coordinates.nominalIndicators.values.filter { it.size > 1 }.map { it.values.toIntArray() }
    }
    private val initialization by lazy {
        witnesses ?: HybridDescentSession.klause(space, candidateBatchSize = 64, poolCapacity = 256)
    }
    private val baked by lazy { space.problem.bake() }

    // Completed observations normally occur in both lists and persist between calls. Sample
    // owns its coordinates. Only reuse a successful check for the very same immutable object.
    private var checkedAnchors: List<Sample> = emptyList()

    /** Number of rows offered to the objective, including repeated probes. */
    var lastAttempts: Int = 0
        private set

    init {
        require(candidateCount > 0 && maxAttempts >= 0 && localSteps >= 0 && neighbors > 0 && starts > 0)
        require(evaluations in 1..Int.MAX_VALUE / 8 && batchSize > 0)
    }

    override fun maximize(acquisition: Acquisition, request: AcquisitionRequest, random: Random): CandidateSelection {
        val box = domains?.takeIf { bounds ->
            witnesses == null && request.context === Context.Empty && acquisition is PointwiseAcquisition &&
                supportsBox(request, bounds)
        }
        val objective = AcquisitionObjective(projection, acquisition, request, validator, box, batchSize, evaluations)
        // Reserve half for generation and refinement. Initialization-only recommendations
        // prioritize eligible observations but still leave a slot for a new witness.
        val historyLimit = when {
            request.excluded.isNotEmpty() -> evaluations / 2
            localSteps == 0 && maxAttempts == 0 -> evaluations
            localSteps == 0 -> maxOf(1, evaluations - 1)
            else -> (evaluations + 1) / 2
        }
        val anchors = request.anchors.asSequence().filter {
            box != null || (validator.valid(it) && space.matches(it, request.context))
        }.take(historyLimit).toList()
        val generated = initialize(request, random, anchors, box)
        val seeds = anchors + generated.witnesses
        val ranked = objective.rank(seeds, if (tieBreak == AcquisitionTieBreak.Random) random else null)
        val candidates = mutableListOf<Sample>()
        ranked.firstOrNull(objective::admits)?.let(candidates::add)
        if (localSteps > 0 && objective.evaluations < evaluations) {
            val geometry = box ?: domains?.takeIf { bounds ->
                request.context === Context.Empty && ranked.all { it.representable(bounds) }
            }
            val mixedBox = mixedDomains?.takeIf {
                request.context === Context.Empty && acquisition is PointwiseAcquisition &&
                    categories.isNotEmpty() && neighbors >= 3 && ranked.isNotEmpty()
            }
            // EI at a completed point can be tiny even when its neighborhood is promising.
            // Reserve one walk for the best scored guide without admitting excluded points.
            val seedsForWalks = if (mixedBox == null) ranked else guideFirst(ranked, anchors)
            candidates += refine(objective, request.context, seedsForWalks, geometry ?: mixedBox, random)
        }
        lastAttempts = objective.attempts
        val winner = candidates.sortedBy(objective::evaluate).firstNotNullOfOrNull(objective::checked)
        val termination = if (winner == null && generated.termination == WitnessTermination.CountReached) {
            WitnessTermination.BudgetExhausted
        } else {
            generated.termination
        }
        return CandidateSelection(winner, termination, objective.evaluations)
    }

    private fun guideFirst(ranked: List<Sample>, anchors: List<Sample>): List<Sample> {
        val history = anchors.toHashSet()
        val guide = ranked.firstOrNull { it in history } ?: return ranked
        return listOf(guide) + ranked.filterNot { it === guide }
    }

    private fun supportsBox(request: AcquisitionRequest, bounds: List<NumericDomain>): Boolean {
        val anchors = request.anchors
        val excluded = request.excluded
        val previous = checkedAnchors
        for ((i, sample) in anchors.withIndex()) {
            if (previous.getOrNull(i) !== sample && !sample.representable(bounds)) return false
        }
        // Pending points precede the completed history in a repeat-free study.
        val offset = excluded.size - anchors.size
        for ((i, sample) in excluded.withIndex()) {
            if (anchors.getOrNull(i - offset) !== sample && !sample.representable(bounds)) return false
        }
        checkedAnchors = anchors.take(4096)
        return true
    }

    private fun refine(
        objective: AcquisitionObjective,
        context: Context,
        ranked: List<Sample>,
        box: List<NumericDomain>?,
        random: Random,
    ): List<Sample> {
        val candidates = mutableListOf<Sample>()
        val source = if (context.hasRealValues) space.conditionedProblem(context) else space.problem
        // Some native relations (e.g. exact algebraic pins) only support source search.
        // Retain the checked source witnesses instead of projecting away such a relation.
        val providers = FactorProjectionProviders.Default
        if (source.factors.any {
                providers.propagation.select(it) == null ||
                    (source.numRealVars > 0 && providers.scoring.select(it) == null)
            }
        ) return emptyList()
        val problem = if (source === space.problem) baked else source.bake()
        val assumptions = space.discreteAssumptionsFor(context)
        if (space.problem.numRealVars == 0) {
            BacktrackSolver(problem).minimize(
                objective,
                BacktrackParams(
                    assumptions = assumptions,
                    randomSeed = random.nextLong(),
                    maxDecisions = evaluations.toLong() * 4,
                    cancellation = ExecutionControl { objective.evaluations >= evaluations },
                ),
            ).assignment?.let(candidates::add)
        } else {
            val solver = if (box == null) LocalSearchSolver(problem) else {
                seededBoxSolver(problem, box, ranked, neighbors, categories)
            }
            val initial = ranked.take(starts).ifEmpty { listOf(null) }
            for ((i, start) in initial.withIndex()) {
                val remaining = evaluations - objective.evaluations
                if (remaining == 0) break
                val allowance = maxOf(1, remaining / (initial.size - i))
                objective.limit = objective.evaluations + allowance
                val stop = objective.attempts + allowance * 4
                val result = solver.minimize(
                    objective,
                    LocalSearchParams(
                        assumptions = assumptions,
                        randomSeed = random.nextLong(),
                        initialAssignment = start,
                        maxFlips = allowance.toLong(),
                        cancellation = ExecutionControl {
                            objective.evaluations >= objective.limit || objective.attempts >= stop
                        },
                    ),
                )
                result.assignment?.let(candidates::add)
            }
        }
        return candidates
    }

    private fun initialize(
        request: AcquisitionRequest,
        random: Random,
        anchors: List<Sample>,
        box: List<NumericDomain>?,
    ): WitnessBatch {
        val assumptions = space.discreteAssumptionsFor(request.context)
        if (box != null) {
            val points = List(minOf(candidateCount, evaluations, maxAttempts)) { i ->
                val x = DoubleArray(box.size) { j ->
                    box[j].fromUnit(if (i % 16 == 15) random.nextInt(2).toDouble() else random.nextDouble())
                }
                Sample(booleanArrayOf(), longArrayOf(), x)
            }
            return WitnessBatch(points, WitnessTermination.CountReached)
        }
        // A flat product of categories and reals needs no LP solves to generate seeds.
        // sampleUnit checks the original constraints. Fall back if mapping a draw fails.
        if (mixed != null && request.context === Context.Empty && anchors.isNotEmpty()) {
            val anchor = DecisionSample(anchors.first())
            val count = minOf(candidateCount, evaluations, maxAttempts)
            val points = ArrayList<Sample>(count)
            for (i in 0 until count) {
                val units = DenseVector.of(DoubleArray(mixed.featureSize) { random.nextDouble() })
                val point = mixed.sampleUnit(units, anchor) ?: break
                points += point.sample
            }
            if (points.size == count) {
                val reason = if (count == candidateCount) {
                    WitnessTermination.CountReached
                } else {
                    WitnessTermination.BudgetExhausted
                }
                return WitnessBatch(points, reason)
            }
        }
        val batch = initialization.witnesses(
            WitnessRequest(
                candidateCount,
                assumptions,
                anchors.take(candidateCount),
                request.excluded,
                maxAttempts,
                request.context,
            ),
            random,
        )
        if (localSteps == 0 || space.problem.numRealVars == 0) return batch
        // Exact affine slices may have no feasible one-coordinate moves. Include interior seeds.
        val points = (anchors + batch.witnesses).filter {
            it.algebraicReals == null && it.symbolicReals == null && validator.valid(it) &&
                space.matches(it, request.context)
        }.distinct()
        val interior = points.zipWithNext().take(starts).mapNotNull { (a, b) -> interpolateWitness(a, b, 0.5) }
        return WitnessBatch(batch.witnesses + interior, batch.termination)
    }
}
