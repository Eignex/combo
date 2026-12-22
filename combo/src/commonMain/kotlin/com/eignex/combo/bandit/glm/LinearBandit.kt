package com.eignex.combo.bandit.glm

import com.eignex.combo.decisions.BanditSample
import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.conditionedProblem
import com.eignex.combo.decisions.minimizeNative
import com.eignex.combo.decisions.unframed
import com.eignex.combo.learning.MergeableEvidence
import com.eignex.combo.shared.ContextualLearner
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.LinearFeatureProjection
import com.eignex.combo.shared.NoFeasibleSampleException
import com.eignex.combo.shared.PredictionLearner
import com.eignex.combo.shared.RegressionLearning
import com.eignex.combo.shared.WitnessRequest
import com.eignex.combo.shared.assignment
import com.eignex.combo.util.RandomSequence
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.propagation.Assumptions
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.objective.LinearObjective
import com.eignex.kumulant.core.PairedStat
import com.eignex.kumulant.core.RegressionStat
import com.eignex.kumulant.core.SeriesStat
import com.eignex.kumulant.stat.regression.glm.LinearPosterior
import com.eignex.kumulant.stat.regression.glm.LinearRegressionResult
import com.eignex.util.linalg.Vector
import kotlin.random.Random

/**
 * Linear-model bandit with posterior sampling over the weights.
 *
 * Each `choose` draws a weight vector from [posterior] given the current snapshot
 * of [regression], asks the [innerOptimizer] for the best-scoring feasible [Sample]
 * under those weights *given the current [Context]*, and yields it. Reward
 * observations [train] the underlying regression stat using the same
 * `(Sample, Context) → feature` projection.
 *
 * Nonlinear parameter scales use shared batch witness search to rank transformed
 * feature scores; [innerOptimizer] is used only for linear source objectives.
 *
 * Pair a [regression] flavour with a matching [posterior]:
 *  - [com.eignex.kumulant.stat.regression.glm.StochasticRegressionStat] + [com.eignex.kumulant.stat.regression.glm.PointPosterior]
 *  - [com.eignex.kumulant.stat.regression.glm.DiagonalRegressionStat] + [com.eignex.kumulant.stat.regression.glm.FactorisedGaussian]
 *  - [com.eignex.kumulant.stat.regression.glm.BayesianRegressionStat] + [com.eignex.kumulant.stat.regression.glm.MultivariateGaussian]
 */
class LinearBandit<R : LinearRegressionResult>(
    val projection: LinearFeatureProjection,
    val regression: RegressionStat<R>,
    val posterior: LinearPosterior<R>,
    val exploration: Double = 1.0,
    val innerOptimizer: (LinearObjective, Assumptions) -> Sample?,
    override val randomSeed: Int = kotlin.time.Clock.System.now().toEpochMilliseconds().toInt(),
    override val maximize: Boolean = true,
    override val rewards: SeriesStat<*>? = null,
    override val trainScore: PairedStat<*>? = null,
    override val testScore: PairedStat<*>? = null,
    /** Optional conditioned optimizer for preserving caller budgets with real context. */
    val contextOptimizer: ((LinearObjective, Assumptions, Context) -> Sample?)? = null,
) : PredictionLearner<LinearLearnerData>, MergeableEvidence<LinearLearnerData>, ContextualLearner {

    val space get() = projection.space

    init {
        require(regression.featureSize == projection.featureSize) {
            "regression has ${regression.featureSize} features, projection has ${projection.featureSize}."
        }
    }

    private val scaledSearch by lazy { HybridDescentSession.klause(space, candidateBatchSize = 64, poolCapacity = 256) }

    private fun scaledChoice(weights: Vector, context: Context, random: Random): BanditSample {
        val batch = scaledSearch.witnesses(
            WitnessRequest(64, projection.assumptionsFor(context), context = context),
            random,
        )
        val sign = if (maximize) 1.0 else -1.0
        val sample = batch.witnesses.maxByOrNull { raw ->
            val features = projection.encode(BanditSample(raw), context)
            require(weights.size == features.size)
            sign * (0 until weights.size).sumOf { weights[it] * features[it] }
        } ?: throw NoFeasibleSampleException("scaled candidate search returned no feasible witness")
        return BanditSample(sample)
    }

    private val randomSequence = RandomSequence(randomSeed)

    private val learning = RegressionLearning(
        regression,
        projection::encode,
        { features -> regression.read().predict(features) },
        rewards,
        trainScore,
        testScore,
    )

    fun predict(sample: BanditSample, context: Context): Double = learning.predict(sample, context)

    fun train(sample: BanditSample, context: Context, reward: Double, weight: Double = 1.0) =
        learning.train(sample, context, reward, weight)

    override fun update(sample: BanditSample, context: Context, reward: Double) =
        update(sample, context, reward, weight = 1.0)

    fun update(sample: BanditSample, context: Context, reward: Double, weight: Double = 1.0) =
        learning.update(sample, context, reward, weight)

    override fun chooseOrThrow(context: Context): BanditSample {
        val rng = randomSequence.next()
        val snapshot = learning.snapshot()
        val sampledWeights = posterior.sample(snapshot, rng, exploration)
        if (projection.hasNonlinearScales) return scaledChoice(sampledWeights, context, rng)
        val objective = projection.toObjective(sampledWeights, snapshot.bias, context, maximize)
        val assumptions = projection.assumptionsFor(context)
        val raw = optimize(objective, assumptions, context)
            ?: throw NoFeasibleSampleException("inner optimizer returned no feasible sample")
        return BanditSample(raw)
    }

    private fun optimize(objective: LinearObjective, assumptions: Assumptions, context: Context): Sample? {
        contextOptimizer?.let { return it(objective, assumptions, context)?.unframed() }
        return space.minimizeLinear(objective, assumptions, context, innerOptimizer)
    }

    override fun optimalOrThrow(context: Context): BanditSample {
        val snapshot = learning.snapshot()
        if (projection.hasNonlinearScales) return scaledChoice(snapshot.weights, context, randomSequence.next())
        val objective = projection.toObjective(snapshot.weights, snapshot.bias, context, maximize)
        val assumptions = projection.assumptionsFor(context)
        val raw = optimize(objective, assumptions, context)
            ?: throw NoFeasibleSampleException("inner optimizer returned no feasible sample")
        return BanditSample(raw)
    }

    // PredictionLearner interface — contextless overloads default to empty context.
    override fun predict(sample: BanditSample): Double = predict(sample, Context.Empty)
    override fun train(sample: BanditSample, reward: Double, weight: Double) = train(
        sample,
        Context.Empty,
        reward,
        weight,
    )
    override fun update(sample: BanditSample, reward: Double, weight: Double) = update(
        sample,
        Context.Empty,
        reward,
        weight,
    )
    override fun chooseOrThrow(): BanditSample = chooseOrThrow(Context.Empty)
    override fun optimalOrThrow(): BanditSample = optimalOrThrow(Context.Empty)

    override fun importData(data: LinearLearnerData) = mergeData(data)

    override fun mergeData(data: LinearLearnerData) {
        @Suppress("UNCHECKED_CAST")
        learning.merge(data.state as R)
    }

    override fun exportData(): LinearLearnerData = LinearLearnerData(learning.snapshot())
}

/** Route a linear objective through the solver appropriate to the space and its pinned context. */
internal fun CompiledDecisionSpace.minimizeLinear(
    objective: LinearObjective,
    assumptions: Assumptions,
    context: Context,
    innerOptimizer: (LinearObjective, Assumptions) -> Sample?,
    backtrack: BacktrackParams = BacktrackParams(maxDecisions = 100_000),
): Sample? {
    if (coordinates.schema == null) {
        return minimizeNative(
            objective,
            context,
            backtrack.copy(assumptions = assumptions),
        ).assignment
    }
    if (!context.hasRealValues && contextFloats.isEmpty()) return innerOptimizer(objective, assumptions)
    return BacktrackSolver(conditionedProblem(context).bake()).minimize(
        objective,
        backtrack.copy(assumptions = assumptions),
    ).assignment?.unframed()
}
