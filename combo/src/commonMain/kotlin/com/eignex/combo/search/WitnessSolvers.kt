package com.eignex.combo.search

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.conditionedProblem
import com.eignex.combo.decisions.sampleResult
import com.eignex.combo.decisions.sourceMinimize
import com.eignex.combo.decisions.sourceSolve
import com.eignex.combo.decisions.unframed
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.ir.IntDomain
import com.eignex.klause.ir.randomValue
import com.eignex.klause.localsearch.LocalSearchParams
import com.eignex.klause.localsearch.LocalSearchSession
import com.eignex.klause.localsearch.LocalSearchSolver
import com.eignex.klause.propagation.Assumptions
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.SolveResult
import com.eignex.klause.solver.objective.LinearObjective
import com.eignex.klause.solver.result.MinimizeResult
import com.eignex.klause.solver.result.SampleResult
import com.eignex.klause.solver.result.TerminationReason
import kotlin.random.Random

/** Solver callbacks bound to one conditioned problem. The caller owns pooling and ranking. */
internal class WitnessSolvers(
    val propose: (Random, Assumptions, Sample?) -> SampleResult,
    val backtrack: (Random, Assumptions) -> SampleResult,
)

internal fun klauseWitnessSolvers(
    space: CompiledDecisionSpace,
    localSearch: LocalSearchParams,
    backtrack: BacktrackParams,
    context: Context,
): WitnessSolvers {
    if (space.coordinates.schema == null) return nativeWitnessSolvers(space, backtrack, context)
    val problem = space.conditionedProblem(context).bake()
    val local = LocalSearchSession(LocalSearchSolver(problem))
    val complete = BacktrackSolver(problem)
    val proposals = ScaledWitnessProposals(space)
    return WitnessSolvers(
        propose = { rng, assumptions, anchor ->
            if (anchor == null && problem.numRealVars > 0) {
                // Solver completions seed independently verified interior proposals.
                // Failed proposals retain the feasible solver witness.
                val objective = LinearObjective(
                    LongArray(problem.numBoolVars) { if (rng.nextBoolean()) 1L else -1L },
                    realCoefficients = DoubleArray(problem.numRealVars) { rng.nextDouble(-1.0, 1.0) },
                )
                val pins = proposals.integerPins(assumptions, rng)
                val proposed = complete.minimize(
                    objective,
                    backtrack.copy(randomSeed = rng.nextLong(), assumptions = pins),
                )
                val result = if (proposed.assignment == null && pins !== assumptions) {
                    complete.minimize(
                        objective,
                        backtrack.copy(randomSeed = rng.nextLong(), assumptions = assumptions),
                    )
                } else {
                    proposed
                }
                val sample = result.assignment?.let {
                    if (!context.hasRealValues) proposals.interior(it, rng) else it.unframed()
                }
                when {
                    sample != null -> SampleResult.Found(sample)
                    result is MinimizeResult.Infeasible -> SampleResult.Infeasible(result.core)
                    result is MinimizeResult.Unknown -> SampleResult.Unknown(result.reason)
                    else -> SampleResult.Unknown(TerminationReason.BudgetExhausted)
                }
            } else {
                val pins = proposals.integerPins(assumptions, rng)
                val proposed = local.sample(
                    localSearch.copy(
                        randomSeed = rng.nextLong(),
                        assumptions = pins,
                        initialAssignment = anchor ?: localSearch.initialAssignment,
                    ),
                )
                if (proposed is SampleResult.Found || pins === assumptions) {
                    proposed
                } else {
                    local.sample(localSearch.copy(randomSeed = rng.nextLong(), assumptions = assumptions))
                }
            }
        },
        backtrack = { rng, assumptions ->
            when (
                val result = complete.solve(
                    backtrack.copy(randomSeed = rng.nextLong(), assumptions = assumptions),
                )
            ) {
                is SolveResult.Sat -> SampleResult.Found(result.assignment.unframed())
                is SolveResult.Unsat -> SampleResult.Infeasible(result.core)
                is SolveResult.Unknown -> SampleResult.Unknown(result.reason)
            }
        },
    )
}

private fun nativeWitnessSolvers(
    space: CompiledDecisionSpace,
    params: BacktrackParams,
    context: Context,
): WitnessSolvers {
    val model = space.conditionedProblem(context)
    val base = space.discreteAssumptionsFor(context)
    fun search(rng: Random, pins: Assumptions, randomize: Boolean): SampleResult {
        // A symbolic pin can make a random objective require transcendental
        // optimization. Candidate generation only needs a feasible witness.
        val symbolic = context.exactRealValues.isNotEmpty()
        val objective = if (randomize && !symbolic) {
            LinearObjective(
                boolWeights = LongArray(model.numBoolVars) { if (rng.nextBoolean()) 1L else -1L },
                intCoefficients = LongArray(model.numIntVars) { if (rng.nextBoolean()) 1L else -1L },
                realCoefficients = DoubleArray(model.numRealVars) { rng.nextDouble(-1.0, 1.0) },
            )
        } else {
            LinearObjective()
        }
        val requested = base.mergedWith(pins)
        var proposed = requested
        if (randomize) {
            for (id in 0 until model.numIntVars) {
                if (id in requested.ints || id in context.exactInts) continue
                val bounds = model.intBounds
                if (!bounds.hasLower(id) || !bounds.hasUpper(id)) continue
                val domain = model.intDomainOrNull(id) ?: IntDomain(bounds.lower(id), bounds.upper(id))
                proposed = proposed.withInt(id, domain.randomValue(rng))
            }
        }
        fun attempt(assumptions: Assumptions): SampleResult {
            val options = params.copy(randomSeed = rng.nextLong(), assumptions = assumptions)
            return if (symbolic) model.sourceSolve(options).sampleResult()
            else model.sourceMinimize(objective, options).sampleResult()
        }
        val result = attempt(proposed)
        if (result is SampleResult.Found) return result
        val fallback = if (proposed === requested) result else attempt(requested)
        return if (!symbolic && fallback is SampleResult.Unknown) {
            model.sourceSolve(
                params.copy(randomSeed = rng.nextLong(), assumptions = requested),
            ).sampleResult()
        } else {
            fallback
        }
    }
    return WitnessSolvers(
        { rng, assumptions, _ -> search(rng, assumptions, true) },
        { rng, assumptions -> search(rng, assumptions, false) },
    )
}
