package com.eignex.combo.bandit.glm

import com.eignex.combo.bo.*
import com.eignex.combo.decisions.BanditSample
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.conditionedProblem
import com.eignex.combo.decisions.minimizeNative
import com.eignex.combo.shared.*
import com.eignex.combo.shared.assignment
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.propagation.Assumptions
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.objective.LinearObjective
import com.eignex.kumulant.core.SeriesStat
import kotlin.random.Random

/**
 * Native linear posterior sampling that keeps nothing per proposal. Feedback carries the proposed
 * sample and its context, so proposals need no identifiers, cancellation or retained context, and
 * memory stays bounded by the regression posterior.
 */
class LinearTrialOptimizer(
    /** Existing native feature projection; statistical inputs arrive as pinned context. */
    val projection: LinearFeatureProjection,
    learning: LinearLearning,
    private val search: WitnessSearch,
    innerOptimizer: (LinearObjective, Assumptions) -> Sample?,
    private val seed: Int = 0,
    maximize: Boolean = true,
    private val rewards: SeriesStat<*>? = null,
    contextOptimizer: ((LinearObjective, Assumptions, Context) -> Sample?)? = null,
) {
    init {
        require(!projection.hasNonlinearScales) { "linear trial proposals currently require linear scales" }
    }

    private var excluded: List<Sample> = emptyList()
    private var round = 0L
    private val learner = learning.materialize(
        projection,
        innerOptimizer,
        seed,
        maximize,
        contextOptimizer = { objective, assumptions, context ->
            val optimized = if (excluded.isNotEmpty()) {
                search.witnesses(
                    WitnessRequest(64, assumptions, exclude = excluded, context = context),
                    Random(seed.toLong() xor round++),
                ).witnesses.minByOrNull(objective::rank)
            } else if (contextOptimizer != null) {
                contextOptimizer(objective, assumptions, context)
            } else if (projection.space.coordinates.schema == null) {
                projection.space.minimizeNative(
                    objective,
                    context,
                    BacktrackParams(maxDecisions = 100_000, assumptions = assumptions),
                ).assignment
            } else if (!context.hasRealValues && projection.space.contextFloats.isEmpty()) {
                innerOptimizer(objective, assumptions)
            } else {
                BacktrackSolver(projection.space.conditionedProblem(context).bake()).minimize(
                    objective,
                    BacktrackParams(maxDecisions = 100_000, assumptions = assumptions),
                ).assignment
            }
            optimized ?: if (projection.space.coordinates.schema == null) {
                search.witnesses(
                    WitnessRequest(64, assumptions, exclude = excluded, context = context),
                    Random(seed.toLong() xor round++),
                ).witnesses.minByOrNull(objective::rank)
            } else {
                null
            }
        },
    )

    private var completed = 0L

    /** Successful outcomes, independent of statistical input observations. */
    val observationCount: Long get() = completed

    /** Predict using the persistent posterior mean and the supplied assignment's original context. */
    fun predict(sample: BanditSample, context: Context): Double = learner.predict(sample, context)

    /** Optimize the posterior mean with the unchanged native linear bandit. */
    fun recommend(context: Context): BanditSample = learner.optimalOrThrow(context)

    /**
     * Up to [count] distinct samples under [context], each from its own posterior draw. Distinctness
     * holds within one call; separate calls may repeat a sample.
     */
    fun propose(count: Int = 1, context: Context = Context.Empty): List<BanditSample> {
        require(count >= 1) { "count must be positive" }
        val samples = mutableListOf<BanditSample>()
        try {
            for (index in 0 until count) {
                val sample = learner.choose(context) ?: break
                samples += sample
                excluded = excluded + sample.sample
            }
        } finally {
            excluded = emptyList()
        }
        return samples
    }

    /** Train on a proposed [sample] under the [context] it was proposed for, with the measured [reward]. */
    fun observe(sample: BanditSample, context: Context, reward: Double, weight: Double = 1.0) {
        require(reward.isFinite()) { "reward must be finite" }
        require(weight.isFinite() && weight > 0.0) { "weight must be positive and finite" }
        learner.train(sample, context, reward, weight)
        completed++
        rewards?.update(reward, weight)
    }

    /**
     * Return the state a fresh optimizer built from the same definition needs to continue: the
     * regression posterior's state, the outcome count and the reward statistic's state.
     * Observations are not retained; the posterior summarizes them. Random streams are not part of
     * the state.
     */
    fun exportState(): LinearTrialOptimizerState = LinearTrialOptimizerState(
        learner.regression.exportState(),
        observationCount,
        rewards?.exportState(),
    )

    /**
     * Check that [state] fits this optimizer's regression and reward statistic without changing
     * anything. Throws [IllegalArgumentException] on a mismatch.
     */
    fun validateState(state: LinearTrialOptimizerState) {
        require(state.observations >= 0L) { "observation count must be nonnegative" }
        learner.regression.validateState(state.regression)
        rewards.validateOptional(state.rewards, "rewards")
    }

    /**
     * Replace the posterior, outcome count and reward statistic with [state]. The whole state is
     * validated first, so a mismatched state throws [IllegalArgumentException] and leaves this
     * optimizer unchanged.
     */
    fun restoreState(state: LinearTrialOptimizerState) {
        validateState(state)
        learner.regression.restoreState(state.regression)
        state.rewards?.let { requireNotNull(rewards).restoreState(it) }
        completed = state.observations
    }
}

/**
 * Rank a witness under a posterior draw from binary64 approximations of its symbolic reals.
 * Exact evaluation refuses an irrational symbolic coordinate, such as one pinned by an exact
 * context, and a ranking that only picks a draw's best witness needs no exact value.
 */
private fun LinearObjective.rank(witness: Sample): Double = evaluate(witness.copy(symbolicReals = null))
