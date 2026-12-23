package com.eignex.combo.bench

import com.eignex.combo.bo.*
import com.eignex.combo.bo.model.GaussianKernel
import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.combo.decisions.*
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.klause.localsearch.LocalSearchParams
import com.eignex.klause.localsearch.LocalSearchSolver
import com.eignex.klause.localsearch.LocalSearchState
import com.eignex.klause.localsearch.Move
import com.eignex.klause.localsearch.MoveSink
import com.eignex.klause.localsearch.movesource.*
import com.eignex.klause.localsearch.strategy.Cbls
import com.eignex.klause.model.FloatSpec
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.checkExactRealSample
import com.eignex.klause.solver.objective.BatchObjective
import com.eignex.klause.solver.result.MinimizeResult
import com.eignex.klause.util.ExecutionControl
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.DenseVector
import com.sun.management.ThreadMXBean
import java.lang.management.ManagementFactory
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

private const val BUDGET = 448
private const val WIDTH = 64
private val clock = ManagementFactory.getThreadMXBean() as ThreadMXBean

// The pilot uses only real [0,1] solver columns, in exactly the order the model reads.
internal class Pilot(val dimensions: Int, val gp: Boolean) {
    val space = DecisionSpaceDef(variables = (0 until dimensions).associate {
        "x$it" to FloatSpec(0.0, 1.0)
    }).compileSpace()
    val transform = SearchTransform(space)
    val baked = space.problem.bake()

    init {
        require(space.problem.numFactors == 0 && space.problem.numBoolVars == 0 && space.problem.numIntVars == 0)
        require(space.problem.numRealVars == dimensions && transform.featureSize == dimensions)
        require(space.problem.realLower.all { it == 0.0 } && space.problem.realUpper.all { it == 1.0 })
    }

    private fun reward(x: DenseMatrix, i: Int) = -(0 until dimensions).sumOf { j ->
        (x[i, j] - (0.17 + 0.66 * j / (dimensions - 1))).pow(2)
    } / dimensions

    private val model = if (gp) {
        val fixture = checkNotNull(javaClass.getResourceAsStream("/search-pilot.txt"))
            .bufferedReader().use { it.readText().trim().split(Regex("\\s+")).map(String::toDouble) }
        val x = DenseMatrix.ofRows(Array(32) { i -> DoubleArray(dimensions) { j -> fixture[i * dimensions + j] } })
        val y = DoubleArray(x.rows) { reward(x, it) }
        val mean = y.average()
        val sd = sqrt(y.sumOf { (it - mean).pow(2) } / y.size)
        val data = TrainingData(x, DenseVector.of(DoubleArray(y.size) { (y[it] - mean) / sd }),
            DenseVector.of(DoubleArray(y.size) { 1.0 }))
        GaussianProcessSurrogate(GaussianProcessConfig(kernel = GaussianKernel.Rbf,
            lengthScale = 0.4 * sqrt(dimensions.toDouble()), mean = 0.0, hyperparameterTrials = 0)).fit(data, Random(0))
    } else null

    fun score(x: DenseMatrix): DoubleArray {
        val m = model?.predict(x) ?: return DoubleArray(x.rows) { reward(x, it) }
        return DoubleArray(x.rows) { m.means[it] + 1.8 * sqrt(m.variances[it]) }
    }
}

internal class Meter(val pilot: Pilot) {
    var rows = 0
    var calls = 0
    var scalar = 0
    var scoreCpu = 0L
    var best = Double.NEGATIVE_INFINITY

    fun evaluate(x: DenseMatrix): DoubleArray {
        val start = clock.currentThreadCpuTime
        val values = pilot.score(x)
        scoreCpu += clock.currentThreadCpuTime - start
        for (i in values.indices) if (rows + i < BUDGET) best = maxOf(best, values[i])
        rows += x.rows
        calls++
        if (x.rows == 1) scalar++
        return values
    }
}

internal open class Scores(val meter: Meter) : BatchObjective {
    override val batchLimit = WIDTH

    override fun evaluate(sample: Sample): Double =
        -meter.evaluate(DenseMatrix.wrap(1, sample.numRealVars, sample.reals))[0]

    override fun evaluateBatch(samples: List<Sample>, scores: DoubleArray) {
        val x = DenseMatrix.zero(samples.size, meter.pilot.dimensions)
        for (j in 0 until x.cols) for (i in samples.indices) x[i, j] = samples[i].approximateRealValue(j)
        val values = meter.evaluate(x)
        for (i in values.indices) scores[i] = -values[i]
    }
}

// One short neighbourhood per pick. Keep CBLS scoring, strict acceptance and restart policy unchanged.
private class BoxMoves : MoveSource {
    override val id = MoveSourceId("box-probe")
    override val phase = Phase.Feasible
    override val pool = Pool.ScoreOnly

    override fun generate(state: LocalSearchState, sink: MoveSink) {
        val rng = state.rng
        val d = state.problem.numRealVars
        val point = state.assignment
        repeat(12) {
            val j = rng.nextInt(d)
            val radius = if (it % 2 == 0) 0.25 else 0.05
            sink.addRealSet(j, (point.realValue(j) + rng.nextDouble(-radius, radius)).coerceIn(0.0, 1.0))
        }
        repeat(4) {
            val weight = if (it == 0) 0.5 else rng.nextDouble()
            sink.addCompound(List(d) { j ->
                val x = point.realValue(j)
                val target = if (it == 0) rng.nextInt(2).toDouble() else rng.nextDouble()
                Move.RealSet(j, x + weight * (target - x))
            })
        }
    }
}

private val klauseArms = listOf("cbls", "packed", "compact", "seeded", "four")
private val empty = AcquisitionRequest(Context.Empty, emptyList(), emptyList())

// Rank the same initial proposals as dense multistart, charging all 64 rows even on a repeated corner.
private fun starts(p: Pilot, meter: Meter, seed: Int, count: Int): List<Sample> {
    val rng = Random(seed)
    val rows = Array(WIDTH) {
        if (rng.nextInt(4) == 0) DoubleArray(p.dimensions) { if (rng.nextBoolean()) 1.0 else 0.0 }
        else DoubleArray(p.dimensions) { rng.nextDouble() }
    }
    val values = meter.evaluate(DenseMatrix.ofRows(rows))
    return rows.indices.shuffled(rng).sortedByDescending { values[it] }.distinctBy { rows[it].asList() }
        .take(count).map { Sample(booleanArrayOf(), longArrayOf(), rows[it]) }
}

private fun runner(p: Pilot, arm: String, factory: (Meter) -> Scores): (Meter, Int) -> Sample {
    if (arm in klauseArms) {
        val stock = arm == "cbls" || arm == "packed"
        val strategy = if (stock) Cbls() else Cbls().copy(sources = listOf(ConfiguredSource(BoxMoves())))
        val solver = LocalSearchSolver(p.baked, strategy)
        return { meter, seed ->
            val scores = factory(meter)
            val starts = when (arm) {
                "seeded" -> starts(p, meter, seed, 1)
                "four" -> starts(p, meter, seed, 4)
                else -> listOf(null)
            }
            // Complete each in-flight batch. Rows beyond a walk's target come out of the next walk's share.
            val remaining = BUDGET - meter.rows
            val offset = meter.rows
            val winners = starts.mapIndexed { i, start ->
                val limit = offset + remaining * (i + 1) / starts.size
                val result = solver.minimize(scores, LocalSearchParams(randomSeed = seed.toLong() + 1009L * i,
                    initialAssignment = start, maxFlips = 10000, cancellation = ExecutionControl { meter.rows >= limit }))
                check(result is MinimizeResult.WithSample) { "No CBLS incumbent: $result" }
                result
            }
            winners.minBy { it.objective }.sample
        }
    }
    val optimizer = when (arm) {
        "multistart" -> BoxAcquisitionOptimizer(p.transform, evaluations = BUDGET, batchSize = WIDTH)
        "general" -> LocalAndRandomSearch(p.transform,
            HybridDescentSession.klause(p.space, candidateBatchSize = 64, poolCapacity = 256))
        else -> error(arm)
    }
    return { meter, seed ->
        val acq = PointwiseAcquisition { x -> DenseVector.of(meter.evaluate(x)) }
        val result = optimizer.maximize(acq, empty, Random(seed))
        check(result.evaluations == meter.rows)
        if (optimizer is BoxAcquisitionOptimizer) check(optimizer.lastFallbackReason == null)
        checkNotNull(result.sample).sample
    }
}

fun main(args: Array<String>) = replay(args, null)

internal fun replay(args: Array<String>, packed: ((Meter) -> Scores)?) {
    check(clock.isThreadCpuTimeEnabled && clock.isThreadAllocatedMemoryEnabled)
    println("objective,d,seed,arm,rows,calls,scalar,cpu_ns,score_cpu_ns,wall_ns,bytes,returned,best_prefix,point")
    val arms = klauseArms.filter { it != "packed" || packed != null } + listOf("multistart", "general")
    val seeds = args.firstOrNull()?.toInt() ?: 7
    require(seeds > 0)
    for (d in listOf(8, 16, 32)) for (gp in listOf(false, true)) {
        val p = Pilot(d, gp)
        if (gp && d == 8) check(kotlin.math.abs(p.score(DenseMatrix.wrap(1, d, DoubleArray(d) { 0.42 }))[0] -
            0.8688462061490959) < 1e-8)
        val label = if (gp) "gp" else "cheap"
        for (seed in -4 until seeds) {
            val controls = mutableMapOf<String, List<Any>>()
            for (index in arms.indices) {
                val arm = arms[(index + seed).mod(arms.size)]
                // Fresh sessions keep a previous seed's witnesses out of the next search.
                val run = runner(p, arm, if (arm == "cbls" || packed == null) ::Scores else packed)
                val meter = Meter(p)
                val bytes = clock.currentThreadAllocatedBytes
                val cpu = clock.currentThreadCpuTime
                val wall = System.nanoTime()
                val winner = run(meter, seed)
                val elapsed = System.nanoTime() - wall
                val used = clock.currentThreadCpuTime - cpu
                val allocated = clock.currentThreadAllocatedBytes - bytes
                check(p.space.problem.checkExactRealSample(winner, ExecutionControl.Never) == true)
                val x = p.transform.encode(DecisionSample(winner)).toDoubleArray()
                check(x.contentEquals(winner.reals))
                val score = p.score(DenseMatrix.wrap(1, d, x))[0]
                check(score.isFinite() && meter.best.isFinite())
                if (arm in klauseArms) check(meter.rows >= BUDGET && meter.calls > meter.scalar)
                if (arm == "cbls" || arm == "packed") {
                    controls[arm] = listOf(meter.rows, meter.calls, meter.scalar, score, meter.best, x.toList())
                }
                if (seed >= 0) println(listOf(label, d, seed, arm, meter.rows, meter.calls, meter.scalar,
                    used, meter.scoreCpu, elapsed, allocated, score, meter.best, x.joinToString(";")).joinToString(","))
            }
            if (packed != null) check(controls.getValue("cbls") == controls.getValue("packed")) {
                "Packed scoring changed a stock search for $label d=$d seed=$seed"
            }
        }
    }
}
