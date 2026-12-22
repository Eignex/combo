package com.eignex.combo.bo

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.SolverCoordinateLayout
import com.eignex.combo.decisions.conditionedProblem
import com.eignex.combo.decisions.unframed
import com.eignex.combo.search.WitnessValidator
import com.eignex.combo.search.interpolateWitness
import com.eignex.combo.shared.WitnessTermination
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.propagation.Assumptions
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.Sample
import com.eignex.util.numbers.BigFraction
import kotlin.math.roundToLong
import kotlin.random.Random

/** One acquisition-search outcome, preserving budget status and work diagnostics. */
class CandidateSelection(
    /** Highest-scoring feasible point found, or null on a complete miss. */
    val sample: DecisionSample?,
    /** Witness-generation termination; a returned incumbent remains valid on budget exhaustion. */
    val termination: WitnessTermination,
    /** Number of acquisition evaluations, including local-search neighbors. */
    val evaluations: Int,
)

/** Frozen hard context, exclusions, and history anchors for acquisition maximization. */
class AcquisitionRequest(
    /** Caller-supplied context pinned by Klause. */
    val context: Context,
    /** Pending assignments excluded from this search. */
    val excluded: List<Sample>,
    /** Observations useful as independently checked initial candidates. */
    val anchors: List<Sample>,
)

/** Acquisition-guided search over original feasible configurations. */
fun interface AcquisitionOptimizer {
    /** Maximize a fixed acquisition function; returned points must obey request context and exclusions. */
    fun maximize(acquisition: Acquisition, request: AcquisitionRequest, random: Random): CandidateSelection
}

/** How equal acquisition scores are ordered, including the flat regions of tree models. */
enum class AcquisitionTieBreak {
    /** Prefer the first candidate in evaluation order. */
    First,

    /** Seeded random ordering of distinct tied points, allowing plateau exploration. */
    Random,
}

/** Bounded multi-start neighborhood policy in normalized decision geometry. */
data class LocalSearchPolicy(
    /** Number of independently refined initial points. */
    val starts: Int = 4,
    /** Consecutive non-improving steps allowed before ending a walk. */
    val plateauSteps: Int = 5,
    /** Initial normalized proposal radius. */
    val initialRadius: Double = 0.25,
    /** Minimum adaptive radius. */
    val minRadius: Double = 0.005,
    /** Maximum adaptive radius after consecutive improvements. */
    val maxRadius: Double = 0.5,
    /** Adapt to progress, or divide the initial radius by the one-based step number when false. */
    val adaptive: Boolean = true,
) {
    init {
        require(starts > 0 && plateauSteps > 0)
        require(minRadius > 0.0 && minRadius <= initialRadius && initialRadius <= maxRadius && maxRadius <= 1.0)
    }
}

/** Radius and stopping rule for joint whole-set moves. */
internal class LocalSearchSchedule(private val policy: LocalSearchPolicy) {
    var radius = policy.initialRadius
        private set
    private var plateau = 0
    private var improvements = 0

    /** Update after a zero-based step and report whether the walk should continue. */
    fun advance(step: Int, improved: Boolean): Boolean {
        if (improved) {
            plateau = 0
            improvements++
            if (policy.adaptive && improvements >= 3) {
                radius = minOf(policy.maxRadius, radius * 2.0)
                improvements = 0
            }
        } else {
            improvements = 0
            plateau++
            if (plateau >= policy.plateauSteps) return false
            if (policy.adaptive && plateau % 2 == 0) radius = maxOf(policy.minRadius, radius * 0.5)
        }
        if (!policy.adaptive) radius = policy.initialRadius / (step + 2.0)
        return true
    }
}

internal class FeasibleNeighborhood(
    private val space: CompiledDecisionSpace,
    private val validator: WitnessValidator = WitnessValidator(space),
) {
    private val solver by lazy { BacktrackSolver(space.coordinates.problem.bake()) }
    private val coordinates = SolverCoordinateLayout(space)
    private val realIds = coordinates.realHandles
    private val names = (space.coordinates.boolVarIdByName.keys + space.numericDomains.keys).distinct()

    fun around(
        anchor: Sample,
        assumptions: Assumptions,
        random: Random,
        radius: Double,
        count: Int,
        peers: List<Sample>,
        context: Context = Context.Empty,
    ): List<Sample> {
        if (space.coordinates.schema == null || names.isEmpty()) return emptyList()
        val scopedSolver = if (!context.hasRealValues) {
            solver
        } else {
            BacktrackSolver(space.conditionedProblem(context).bake())
        }
        return List(count) { index ->
            if (peers.isNotEmpty() && index % 2 == 0) {
                val peer = peers[random.nextInt(peers.size)]
                val fraction = if (index == 0) 0.5 else random.nextDouble()
                return@List interpolateWitness(anchor, peer, fraction)?.takeIf {
                    space.matches(it, assumptions) &&
                        (context === Context.Empty || space.matches(it, context)) && validator.valid(it)
                }
            }
            val name = names[random.nextInt(names.size)]
            if (space.contextFloats.any { it.name == name }) return@List null
            val boolId = space.coordinates.boolVarIdByName[name]
            val intId = space.coordinates.intVarIdByName[name]
            val realId = realIds.entries.firstOrNull { it.value.name == name }?.key
            if (boolId != null && boolId !in assumptions.bools) {
                scopedSolver.sample(
                    BacktrackParams(
                        maxDecisions = 256L,
                        randomSeed = random.nextLong(),
                        assumptions = assumptions.mergedWith(
                            Assumptions(bools = mapOf(boolId to !anchor.boolValue(boolId))),
                        ),
                    ),
                ).assignment?.unframed()
            } else if (intId != null && intId !in assumptions.ints) {
                val domain = space.numericDomains[name] ?: return@List null
                val lo = domain.feature(domain.min)
                val hi = domain.feature(domain.max)
                val sourceValue = anchor.intValue(intId).toDouble()
                val unit = if (lo == hi) 0.0 else (domain.feature(sourceValue) - lo) / (hi - lo)
                val proposed = domain.fromUnit((unit + random.nextDouble(-radius, radius)).coerceIn(0.0, 1.0))
                val value = proposed.roundToLong()
                scopedSolver.sample(
                    BacktrackParams(
                        maxDecisions = 256L,
                        randomSeed = random.nextLong(),
                        assumptions = assumptions.mergedWith(Assumptions(ints = mapOf(intId to value))),
                    ),
                ).assignment?.unframed()
            } else if (realId != null) {
                val domain = space.numericDomains[name] ?: return@List null
                val lo = domain.feature(domain.min)
                val hi = domain.feature(domain.max)
                val reals = anchor.reals
                val exact = (anchor.exactReals ?: reals.map { BigFraction.ofDouble(it)!! }).toMutableList()
                val unit = if (lo == hi) 0.0 else (domain.feature(reals[realId]) - lo) / (hi - lo)
                reals[realId] = domain.fromUnit((unit + random.nextDouble(-radius, radius)).coerceIn(0.0, 1.0))
                exact[realId] = BigFraction.ofDouble(reals[realId])!!
                val point = Sample(
                    anchor.bools,
                    anchor.ints,
                    reals,
                    exactReals = exact,
                )
                point.takeIf {
                    space.matches(it, assumptions) &&
                        (context === Context.Empty || space.matches(it, context)) && validator.valid(it)
                }
            } else {
                null
            }
        }.filterNotNull()
    }
}
