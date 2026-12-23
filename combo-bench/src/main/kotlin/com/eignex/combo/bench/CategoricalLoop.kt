package com.eignex.combo.bench

import com.eignex.combo.bo.*
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.DecisionSpaceDef
import com.eignex.combo.decisions.compileSpace
import com.eignex.klause.model.BoolSpec
import com.eignex.klause.model.FloatSpec
import com.eignex.klause.model.NominalSpec
import com.eignex.klause.solver.Sample
import com.eignex.util.numbers.BigFraction
import java.io.BufferedReader
import java.io.PrintWriter

/** Per-study header followed by one simulator loss per trial. Python owns the objective. */
object CategoricalLoop {
    @JvmStatic
    fun main(args: Array<String>) {
        require(args.isEmpty() || args.contentEquals(arrayOf("--baseline")))
        run(System.`in`.bufferedReader(), PrintWriter(System.out, true), baseline = args.isNotEmpty())
    }

    internal fun run(input: BufferedReader, output: PrintWriter, baseline: Boolean = false) {
        fun reward() = -checkNotNull(input.readLine()) { "Missing simulator loss" }.toDouble()
        while (true) {
            val header = input.readLine() ?: return
            val (dimension, choices, seed, trials, categorical) = header.split(' ').map(String::toInt)
            require(categorical in 1..dimension && choices >= 2 && trials >= 2)
            val labels = List(choices) { it.toString() }
            val names = List(dimension) { "x_$it" }
            val space = DecisionSpaceDef(variables = names.indices.associate { i ->
                names[i] to when {
                    i >= categorical -> FloatSpec(-5.0, 5.0)
                    choices == 2 -> BoolSpec
                    else -> NominalSpec(labels)
                }
            }).compileSpace()
            val coordinates = space.coordinates
            val realIds = coordinates.realHandles.entries.associate { it.value.name to it.key }
            val transform = SearchTransform(space)
            val mixed = !baseline && categorical < dimension && choices > 2
            val gp = if (mixed) transform.mixedGaussianProcess() else GaussianProcessSurrogate()
            val optimizer = BayesianOptimizer(
                transform, gp, acquisitionOptimizer = KlauseAcquisitionOptimizer(transform, mixedMoves = mixed),
                acquisitionFactory = ExpectedImprovement(), initialDesign = RandomInitialDesign(1, 0.0),
                randomSeed = seed, outcome = OutcomeSpec(standardize = true, noise = ObservationNoise.Deterministic),
                repeatPolicy = RepeatPolicy.Never,
            )
            // Vizier uses category index zero for its centering trial, before the hidden permutation.
            val center = BooleanArray(space.problem.numBoolVars)
            for (ids in coordinates.nominalIndicators.values) center[ids.getValue("0")] = true
            val reals = DoubleArray(dimension - categorical)
            val initial = Sample(center, longArrayOf(), reals, exactReals = reals.map { BigFraction.ofDouble(it)!! })
            optimizer.train(DecisionSample(initial), reward(), 1.0)
            repeat(trials - 1) {
                val start = System.nanoTime()
                val trial = optimizer.suggest(1).single()
                val elapsed = System.nanoTime() - start
                val point = trial.sample.sample
                val indices = names.joinToString(" ") { name ->
                    if (name in realIds) {
                        point.approximateRealValue(realIds.getValue(name)).toString()
                    } else if (choices == 2) {
                        if (point.boolValue(coordinates.boolVarIdByName.getValue(name))) "1" else "0"
                    } else {
                        coordinates.nominalIndicators.getValue(name).entries.single { point.boolValue(it.value) }.key
                    }
                }
                output.println("$elapsed ${checkNotNull(optimizer.lastSuggestion).acquisitionEvaluations} $indices")
                optimizer.complete(trial.id, reward())
            }
            output.println("done")
        }
    }
}
