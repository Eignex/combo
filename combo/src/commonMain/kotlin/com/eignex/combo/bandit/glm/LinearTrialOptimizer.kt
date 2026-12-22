package com.eignex.combo.bandit.glm

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.learning.Checkpointable
import com.eignex.combo.learning.validateOptional
import com.eignex.combo.search.minimizeLinear
import com.eignex.combo.shared.ContextualLearner
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.LinearFeatureProjection
import com.eignex.combo.shared.WitnessRequest
import com.eignex.combo.shared.WitnessSearch
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.propagation.Assumptions
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.objective.LinearObjective
import com.eignex.kumulant.core.SeriesStat
import com.eignex.kumulant.schema.spec.BayesianRegression
import com.eignex.kumulant.stat.regression.glm.MultivariateGaussian
import kotlin.random.Random

/**
 * Streaming linear posterior sampling with caller-managed feedback. Keep each proposed sample
 * and its context until you observe its reward. Use [com.eignex.combo.bo.TrialOptimizer] when
 * the optimizer should reserve assignments and track their completion by ID.
 */
typealias StreamingLinearOptimizer = LinearTrialOptimizer

/**
 * Implementation of [StreamingLinearOptimizer]. Each batch draws from a [LinearBandit] and
 * excludes earlier choices in that batch. The caller tracks outstanding evaluations.
 * Use [build] for the default Bayesian regression and Klause search.
 */
class LinearTrialOptimizer(
    /** Encoding of decisions and pinned context for the regression model. */
    val projection: LinearFeatureProjection,
    learning: LinearLearning,
    private val search: WitnessSearch,
    innerOptimizer: (LinearObjective, Assumptions) -> Sample?,
    private val seed: Int = 0,
    maximize: Boolean = true,
    private val rewards: SeriesStat<*>? = null,
    contextOptimizer: ((LinearObjective, Assumptions, Context) -> Sample?)? = null,
) : ContextualLearner, Checkpointable<StreamingLinearOptimizerState> {
    init {
        require(!projection.hasNonlinearScales) { "streaming linear proposals require linear scales" }
    }

    private var excluded: List<Sample> = emptyList()
    private var round = 0L
    private val learner = learning.materialize(
        projection,
        innerOptimizer,
        seed,
        maximize,
        contextOptimizer = { objective, assumptions, context ->
            val space = projection.space
            fun bestWitness(): Sample? = search.witnesses(
                WitnessRequest(64, assumptions, exclude = excluded, context = context),
                Random(seed.toLong() xor round++),
            ).witnesses.minByOrNull(objective::rank)

            val optimized = when {
                excluded.isNotEmpty() -> bestWitness()
                contextOptimizer != null -> contextOptimizer(objective, assumptions, context)
                else -> space.minimizeLinear(objective, assumptions, context, innerOptimizer)
            }
            optimized ?: if (space.coordinates.schema == null) bestWitness() else null
        },
    )

    private var completed = 0L

    /** Number of successful calls to [observe]. */
    val observationCount: Long get() = completed

    override fun chooseOrThrow(context: Context): DecisionSample = learner.chooseOrThrow(context)

    override fun optimalOrThrow(context: Context): DecisionSample = recommend(context)

    override fun update(sample: DecisionSample, context: Context, reward: Double) = observe(sample, context, reward)

    /** Predict using the persistent posterior mean and the supplied assignment's original context. */
    fun predict(sample: DecisionSample, context: Context): Double = learner.predict(sample, context)

    /** Choose a decision using the posterior mean without reserving it. */
    fun recommend(context: Context): DecisionSample = learner.optimalOrThrow(context)

    /**
     * Up to [count] distinct samples under [context], each from its own posterior draw. Distinctness
     * holds within one call; separate calls may repeat a sample.
     */
    fun propose(count: Int = 1, context: Context = Context.Empty): List<DecisionSample> {
        require(count >= 1) { "count must be positive" }
        val samples = mutableListOf<DecisionSample>()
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
    fun observe(sample: DecisionSample, context: Context, reward: Double, weight: Double = 1.0) {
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
    override fun exportState(): StreamingLinearOptimizerState = StreamingLinearOptimizerState(
        learner.regression.exportState(),
        observationCount,
        rewards?.exportState(),
    )

    /**
     * Check that [state] fits this optimizer's regression and reward statistic without changing
     * anything. Throws [IllegalArgumentException] on a mismatch.
     */
    override fun validateState(state: StreamingLinearOptimizerState) {
        require(state.observations >= 0L) { "observation count must be nonnegative" }
        learner.regression.validateState(state.regression)
        rewards.validateOptional(state.rewards, "rewards")
    }

    /**
     * Replace the posterior, outcome count and reward statistic with [state]. The whole state is
     * validated first, so a mismatched state throws [IllegalArgumentException] and leaves this
     * optimizer unchanged.
     */
    override fun restoreState(state: StreamingLinearOptimizerState) {
        validateState(state)
        learner.regression.restoreState(state.regression)
        state.rewards?.let { requireNotNull(rewards).restoreState(it) }
        completed = state.observations
    }

    /** Default construction for linear-scale decision spaces. */
    companion object {
        /**
         * Build a streaming optimizer with Bayesian regression and Gaussian posterior sampling.
         * Set [maximize] to false for costs. Supply a witness search to customize the solver or prior.
         */
        fun build(
            space: CompiledDecisionSpace,
            seed: Int = 0,
            maximize: Boolean = true,
        ): StreamingLinearOptimizer = build(space, HybridDescentSession.klause(space), seed = seed, maximize = maximize)

        /**
         * Build a streaming learner with caller-configured search and posterior sampling.
         * [backtrack] controls objective minimization for discrete, real and native contexts.
         * [search] supplies distinct batch candidates and fallback witnesses on native problems.
         * Configure cancellation on both if they share a deadline. The context supplies all pins.
         * Omit [learning] to use the default Bayesian regression. [rewards] receives each observation once.
         */
        fun build(
            space: CompiledDecisionSpace,
            search: WitnessSearch,
            learning: LinearLearning? = null,
            backtrack: BacktrackParams = BacktrackParams(maxDecisions = 100_000),
            seed: Int = 0,
            maximize: Boolean = true,
            rewards: SeriesStat<*>? = null,
        ): StreamingLinearOptimizer {
            require(backtrack.assumptions.isEmpty && backtrack.assumptions.deductions.isEmpty) {
                "supply pins through the decision context"
            }
            val projection = LinearFeatureProjection(space)
            val solver by lazy { BacktrackSolver(space.problem.bake()) }
            fun minimize(objective: LinearObjective, pins: Assumptions): Sample? =
                solver.minimize(objective, backtrack.copy(assumptions = pins)).assignment

            return LinearTrialOptimizer(
                projection,
                learning ?: LinearLearning(BayesianRegression(projection.featureSize), MultivariateGaussian),
                search,
                ::minimize,
                seed,
                maximize,
                rewards,
                contextOptimizer = { objective, pins, context ->
                    space.minimizeLinear(objective, pins, context, ::minimize, backtrack)
                },
            )
        }
    }
}

/**
 * Rank a witness under a posterior draw from binary64 approximations of its symbolic reals.
 * Exact evaluation refuses an irrational symbolic coordinate, such as one pinned by an exact
 * context, and a ranking that only picks a draw's best witness needs no exact value.
 */
private fun LinearObjective.rank(witness: Sample): Double = evaluate(witness.copy(symbolicReals = null))
