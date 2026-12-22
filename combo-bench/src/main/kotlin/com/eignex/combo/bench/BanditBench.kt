package com.eignex.combo.bench

import com.eignex.combo.bandit.dt.RandomForestBandit
import com.eignex.combo.bandit.glm.LinearLearning
import com.eignex.combo.bandit.glm.StreamingLinearOptimizer
import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.DecisionSpace
import com.eignex.combo.decisions.context
import com.eignex.combo.shared.ContextualLearner
import com.eignex.combo.shared.LinearFeatureProjection
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.propagation.bake
import com.eignex.klause.schema.ge
import com.eignex.kumulant.schema.spec.BayesianRegression
import com.eignex.kumulant.stat.regression.glm.MultivariateGaussian
import com.eignex.kumulant.stat.regression.tree.RegressionTreeConfig
import com.eignex.lab.bench.BenchMetric
import com.eignex.lab.bench.MetricDirection
import java.nio.file.Files
import java.nio.file.Path
import kotlin.random.Random

internal object BanditBench {
    val workloads = setOf("changing-load", "delayed", "drift", "nonlinear")
    val algorithms = setOf(
        "linear", "online-forest", "random", "linear-low", "linear-tight", "linear-shrink",
        "forest-small", "forest-wide", "forest-conservative",
    )

    private class Pool : DecisionSpace() {
        val workers by intVar(1, 8)
        val load by contextInt(1, 6)
        val capacity by constraint { workers ge load }
        val loadEffect by interact(load, workers)
    }

    private fun learner(algorithm: String, space: CompiledDecisionSpace, seed: Int): ContextualLearner? =
        when (algorithm) {
            "random" -> null
            "linear" -> StreamingLinearOptimizer.build(space, seed)
            "online-forest" -> RandomForestBandit.build(space, randomSeed = seed)
            "forest-small", "forest-wide" -> RandomForestBandit.build(space, randomSeed = seed,
                candidateBatchSize = if (algorithm == "forest-small") 2 else 16)
            "forest-conservative" -> RandomForestBandit.build(space, randomSeed = seed, config = RegressionTreeConfig(tau = 0.05))
            "linear-low", "linear-tight", "linear-shrink" -> {
                val projection = LinearFeatureProjection(space)
                val solver = BacktrackSolver(space.problem.bake())
                val variance = when (algorithm) {
                    "linear-tight" -> 0.1
                    "linear-shrink" -> 0.01
                    else -> 1.0
                }
                val learning = LinearLearning(
                    BayesianRegression(projection.featureSize, priorVariance = variance),
                    MultivariateGaussian, exploration = if (algorithm == "linear-low") 0.25 else 1.0,
                )
                learning.materialize(projection, { objective, pins ->
                    solver.minimize(objective, BacktrackParams(maxDecisions = 100_000, assumptions = pins)).assignment
                }, seed, maximize = true)
            }
            else -> error("Unknown policy: $algorithm")
        }

    private fun mean(workload: String, load: Int, workers: Int, secondHalf: Boolean): Double {
        if (workload == "nonlinear") {
            val error = (workers - load - 2) / 6.0
            return 1.0 - error * error
        }
        val direction = if (workload == "drift" && secondHalf) -1 else 1
        return 0.5 + direction * (load - 3.5) * (workers - 4.5) / 17.5
    }

    fun run(workload: String, algorithm: String, seed: Int, budget: Int, report: Path): List<BenchMetric> {
        val pool = Pool()
        val space = pool.compileSpace()
        val policy = learner(algorithm, space, seed)
        // Policy draws must never change the workload or the observation noise.
        val loads = Random(seed xor 0x6c6f6164)
        val noise = Random(seed xor 0x6e6f6973)
        val random = Random(seed)
        val delay = if (workload == "delayed") 8 else 0
        val pending = ArrayDeque<() -> Unit>()
        var cumulative = 0.0
        var late = 0.0
        var updates = 0
        val start = System.nanoTime()
        Files.newBufferedWriter(report.resolve("$algorithm.csv")).use { out ->
            out.appendLine("step,load,workers,mean,noise,observed,oracle,regret,cumulative_regret,prior_updates")
            repeat(budget) { step ->
                val load = loads.nextInt(1, 7)
                val given = context { set(pool.load, load) }
                val sample = policy?.chooseOrThrow(given)
                val workers = if (sample == null) random.nextInt(load, 9) else {
                    check(space.matches(sample.sample, given))
                    space.coordinates.decode(pool.workers, sample.sample).toInt()
                }
                check(workers in load..8)
                val secondHalf = step >= budget / 2
                val truth = mean(workload, load, workers, secondHalf)
                val oracle = (load..8).maxOf { mean(workload, load, it, secondHalf) }
                val shock = noise.nextDouble(-0.1, 0.1)
                val observed = truth + shock
                val regret = oracle - truth
                cumulative += regret
                if (secondHalf) late += regret
                out.appendLine("${step + 1},$load,$workers,$truth,$shock,$observed,$oracle,$regret,$cumulative,$updates")
                if (policy != null) {
                    val choice = requireNotNull(sample)
                    pending.addLast {
                        policy.update(choice, given, observed)
                        updates++
                    }
                    if (pending.size > delay) pending.removeFirst().invoke()
                }
            }
        }
        while (pending.isNotEmpty()) pending.removeFirst().invoke()
        check(policy == null || updates == budget)
        return listOf(
            BenchMetric("$algorithm.cumulative-regret", cumulative, "reward", MetricDirection.LOWER),
            BenchMetric("$algorithm.second-half-regret", late, "reward", MetricDirection.LOWER),
            BenchMetric("$algorithm.evaluations", budget.toDouble(), "evaluations"),
            BenchMetric("$algorithm.elapsed", (System.nanoTime() - start) / 1e9, "seconds"),
        )
    }
}
