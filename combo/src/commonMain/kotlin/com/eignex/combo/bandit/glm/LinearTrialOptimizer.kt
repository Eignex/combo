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

/** Native linear posterior sampling with the shared asynchronous study lifecycle. */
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
) : TrialOptimizer {
    init {
        require(!projection.hasNonlinearScales) { "linear trial proposals currently require linear scales" }
    }

    private val study = Study(projection.space, retainClosed = false)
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

    /** Pending trials only; a trial is forgotten when it closes, so memory stays bounded by open proposals. */
    override val trials: List<Trial> get() = study.trials
    override val nextTrialId: Long get() = study.nextTrialId

    /** Predict using the persistent posterior mean and the supplied assignment's original context. */
    fun predict(sample: BanditSample, context: Context): Double = learner.predict(sample, context)

    /** Optimize the posterior mean with the unchanged native linear bandit. */
    fun recommend(context: Context): BanditSample = learner.optimalOrThrow(context)

    override fun suggest(count: Int, context: Context): TrialBatch = study.suggest({ snapshot, requested, given ->
        val samples = mutableListOf<BanditSample>()
        excluded = snapshot.pending.map { it.sample.sample }
        try {
            for (index in 0 until requested) {
                val sample = learner.choose(given) ?: break
                samples += sample
                excluded = excluded + sample.sample
            }
        } finally {
            excluded = emptyList()
        }
        val termination = if (samples.size == requested) {
            WitnessTermination.CountReached
        } else {
            WitnessTermination.BudgetExhausted
        }
        ProposalBatch(samples, termination)
    }, count, context)

    override fun complete(id: Long, reward: Double, weight: Double, noiseVariance: Double?) {
        require(noiseVariance == null) { "linear learning does not support per-observation noiseVariance" }
        study.completeWith(id, reward, weight, noiseVariance) { trial, committed ->
            learner.train(trial.sample, trial.context, reward, weight)
            completed++
            committed()
        }
        rewards?.update(reward, weight)
    }

    /**
     * Return the state a fresh optimizer built from the same definition needs to continue: the
     * regression posterior's state, the outcome count, pending trials, the next trial identifier and
     * the reward statistic's state. Observations are not retained; the posterior summarizes them.
     * Random streams are not part of the state.
     */
    fun exportState(): LinearTrialOptimizerState = LinearTrialOptimizerState(
        learner.regression.exportState(),
        observationCount,
        study.exportPending(),
        study.nextTrialId,
        rewards?.exportState(),
    )

    /**
     * Check that [state] fits this optimizer's decision space, regression and reward statistic
     * without changing anything. Throws [IllegalArgumentException] on a mismatch.
     */
    fun validateState(state: LinearTrialOptimizerState) {
        restorable(state)
    }

    /**
     * Replace the posterior, trials, outcome count and reward statistic with [state]. The whole state
     * is validated first, so a mismatched state throws [IllegalArgumentException] and leaves this
     * optimizer unchanged. Closed trials are dropped; pending trials keep their identifiers.
     */
    fun restoreState(state: LinearTrialOptimizerState) {
        val pending = restorable(state)
        study.restoreTrials(pending, state.nextTrialId)
        learner.regression.restoreState(state.regression)
        state.rewards?.let { requireNotNull(rewards).restoreState(it) }
        completed = state.observations
    }

    private fun restorable(state: LinearTrialOptimizerState): List<Trial> {
        require(state.observations >= 0L) { "observation count must be nonnegative" }
        learner.regression.validateState(state.regression)
        rewards.validateOptional(state.rewards, "rewards")
        return projection.space.restorePending(state.pending, state.nextTrialId)
    }

    override fun fail(id: Long, reason: String) = study.fail(id, reason)
    override fun cancel(id: Long, reason: String?) = study.cancel(id, reason)
}

/**
 * Rank a witness under a posterior draw from binary64 approximations of its symbolic reals.
 * Exact evaluation refuses an irrational symbolic coordinate, such as one pinned by an exact
 * context, and a ranking that only picks a draw's best witness needs no exact value.
 */
private fun LinearObjective.rank(witness: Sample): Double = evaluate(witness.copy(symbolicReals = null))
