package com.eignex.combo.bench

import com.eignex.combo.bench.diagnostics.backendIdentity
import com.eignex.combo.bench.diagnostics.runtimeInventory
import com.eignex.combo.bo.*
import com.eignex.combo.bo.model.GaussianKernel
import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.combo.decisions.*
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.WitnessSearch
import com.eignex.combo.shared.WitnessTermination
import com.eignex.klause.model.FloatSpec
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.checkExactRealSample
import com.eignex.klause.util.ExecutionControl
import com.eignex.lab.bench.*
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.DenseVector
import com.eignex.util.numbers.BigFraction
import java.lang.management.ManagementFactory
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.*
import kotlin.random.Random

/** Same-attempt comparisons. Keep case identity independent of the selected arms. */
internal object SearchBench {
    private val options = setOf("study", "phase", "workloads", "dimensions", "history", "seeds", "repetitions",
        "arms", "budget", "scores", "batch", "model", "width", "population", "warmup", "samples", "anchors",
        "timeout-seconds", "memory-mib", "deadline-ms", "recommend")
    private val families = setOf("pilot", "smooth", "rotated", "multimodal", "boundary", "sparse", "noisy", "plateau")
    private val strategies = setOf("general", "uniform", "multistart", "population", "seeded")

    fun plan(request: BenchRequest): List<BenchCase> {
        val p = request.parameters
        require(p.keys.all { it in options } && p["study"] == "search")
        fun list(k: String, default: String) = (p[k] ?: default).split(',').also {
            require(it.none(String::isBlank) && it.distinct().size == it.size)
        }
        fun numbers(k: String, default: String) = list(k, default).map(String::toInt).also {
            require(it.distinct().size == it.size)
        }
        fun int(k: String, default: Int, range: IntRange) =
            (p[k]?.toInt() ?: default).also { require(it in range) { "Invalid $k" } }
        val phase = (p["phase"] ?: "frozen").also { require(it in setOf("cheap", "frozen", "loop")) }
        val names = list("workloads", "smooth").also { require(it.all(families::contains)) }
        val dims = numbers("dimensions", "8").also { require(it.all { d -> d in 2..256 }) }
        val seeds = numbers("seeds", "1")
        val n = int("history", if (phase == "loop") 8 else 32, 2..512)
        val arms = list("arms", "general,multistart,population,uniform").also { require(it.all(strategies::contains)) }
        val model = (p["model"] ?: if (phase == "loop") "gp-ei" else "gp-ucb")
            .also { require(it in setOf("gp-ucb", "gp-ei", "forest-ei", "pilot-ucb")) }
        val batch = int("batch", 1, 1..4)
        val samples = int("samples", 1, 1..100)
        val warmup = int("warmup", 0, 0..20)
        val anchors = (p["anchors"] ?: "false").toBooleanStrict()
        val deadline = int("deadline-ms", 0, 0..60000)
        val recommend = (p["recommend"] ?: "false").toBooleanStrict()
        require(!recommend || phase == "loop")
        require(deadline == 0 || phase != "loop" && !anchors) { "Deadline probes require unanchored boxes" }
        val budget = int("budget", 25, 1..512)
        val scores = int("scores", 448, 1..75000)
        if ("general" in arms) require(scores == 448) { "General uses the historical 64 + 4 x 8 x 12 schedule" }
        if ("pilot" in names) require(phase == "frozen" && n == 32 && model == "gp-ucb")
        if (model == "pilot-ucb") require(phase == "loop" && batch == 1 && names.all { it in setOf("smooth", "rotated") })
        if (phase == "loop") require(samples == 1 && warmup == 0 && !anchors)
        else require(batch == 1)
        val repeats = int("repetitions", 1, 1..100)
        val resources = BenchResources(1, int("memory-mib", 2048, 2048..16384).toLong(),
            int("timeout-seconds", 1200, 1..7200).toLong())
        val common = mapOf("study" to "search", "phase" to phase, "arms" to arms.joinToString(","),
            "history" to "$n", "model" to model, "budget" to "$budget", "scores" to "$scores", "batch" to "$batch",
            "samples" to "$samples", "warmup" to "$warmup", "anchors" to "$anchors",
            "deadline-ms" to "$deadline", "recommend" to "$recommend",
            "width" to int("width", 64, 1..1024).toString(), "population" to int("population", 32, 2..1024).toString())
        return buildList {
            for (name in names) for (d in dims) for (seed in seeds) for (rep in 1..repeats) {
                val row = common + mapOf("workloads" to name, "dimensions" to "$d", "seeds" to "$seed", "repetitions" to "$rep")
                add(BenchCase("search/$phase/$name/$model/d$d/n$n/$seed/$rep", row, resources))
            }
        }
    }

    fun run(case: BenchCase, context: BenchContext): BenchResult {
        val p = case.parameters
        val expected = plan(BenchRequest(p + mapOf("timeout-seconds" to case.resources.timeoutSeconds.toString(),
            "memory-mib" to case.resources.memoryMiB.toString())))
        // The worker attaches this receipt after planning, even for cases without file inputs.
        val planned = case.copy(attributes = case.attributes - "labInputDigest")
        require(expected.last() == planned && expected.size == p.getValue("repetitions").toInt()) { "Invalid search case" }
        val report = Files.createDirectory(context.reportPath())
        Files.writeString(report.resolve("runtime.txt"), "$p\n${backendIdentity()}\n${runtimeInventory()}\n")
        val row = SearchRow(p)
        if (p["phase"] == "loop" || p["workloads"] == "pilot") row.writeInitial(report)
        val arms = p.getValue("arms").split(',')
        val offset = (p.getValue("repetitions").toInt() - 1 + row.seed.mod(arms.size)) % arms.size
        val metrics = (arms.drop(offset) + arms.take(offset)).flatMap { row.run(it, report) }
        return BenchResult(case.id, metrics = metrics, artifacts = context.artifacts())
    }
}

private fun point(x: DoubleArray) = DecisionSample(Sample(booleanArrayOf(), longArrayOf(), x,
    exactReals = x.map { BigFraction.ofDouble(it)!! }))

private fun ucb(model: FittedSurrogate) = PointwiseAcquisition { x ->
    val m = model.predict(x)
    DenseVector.of(DoubleArray(x.rows) { m.means[it] + 1.8 * sqrt(m.variances[it]) })
}

private class SearchRow(private val p: Map<String, String>) {
    private fun int(k: String) = p.getValue(k).toInt()
    val seed = int("seeds")
    private val d = int("dimensions")
    private val n = int("history")
    private val family = p.getValue("workloads")
    private val phase = p.getValue("phase")
    private val space = DecisionSpaceDef(variables = (0 until d).associate { "x$it" to FloatSpec(0.0, 1.0) }).compileSpace()
    private val transform = SearchTransform(space)
    private val initial = if (family == "pilot" && d <= 32) {
        // NumPy default_rng(42).random(1024), row-major, shared with the Python reference.
        val values = requireNotNull(javaClass.getResourceAsStream("/search-pilot.txt"))
            .bufferedReader().use { it.readText().trim().split(Regex("\\s+")).map(String::toDouble) }
        List(n) { i -> DoubleArray(d) { j -> values[i * d + j] } }
    } else {
        // Keep the wider pilot independent of the search seed. Eagle reads this design from initial.csv.
        val rng = if (family == "pilot") Random(42) else Random(seed xor 0x757675)
        List(n) { DoubleArray(d) { rng.nextDouble() } }
    }
    fun writeInitial(report: Path) {
        Files.write(report.resolve("initial.csv"), initial.map { it.joinToString(";") })
    }

    private val noise = if (family == "noisy") 0.03 else 0.0
    private val center = DoubleArray(d) { j -> if (family == "boundary") (j % 2).toDouble() else 0.17 + 0.66 * j / (d - 1) }
    private val rewards = DoubleArray(n) { -loss(initial[it]) }.also {
        val rng = Random(seed xor 0xabc)
        for (i in it.indices) it[i] += noise * rng.nextDouble(-1.0, 1.0)
    }
    private fun pilotGp() = GaussianProcessSurrogate(GaussianProcessConfig(kernel = GaussianKernel.Rbf,
        lengthScale = 0.4 * sqrt(d.toDouble()), mean = 0.0, hyperparameterTrials = 0))

    private val fitted by lazy {
        val mean = rewards.average()
        val sd = sqrt(rewards.sumOf { (it - mean).pow(2) } / n).coerceAtLeast(1e-12)
        val standardized = DoubleArray(n) { (rewards[it] - mean) / sd }
        val data = TrainingData(DenseMatrix.ofRows(initial.toTypedArray()), DenseVector.of(standardized),
            DenseVector.of(DoubleArray(n) { 1.0 }))
        val model = if (p["model"] == "forest-ei") ForestSurrogate().fit(data, Random(seed))
        else pilotGp().fit(data, Random(seed))
        if (p["model"] == "gp-ucb") ucb(model)
        else ExpectedImprovement().create(AcquisitionContext(model, standardized.max(), OutcomeSpec()), Random(seed))
    }

    private fun loss(x: DoubleArray): Double {
        val k = if (family == "sparse") 2 else d
        return (0 until k).sumOf { j ->
            val t = x[j] - center[j]
            when (family) {
                "rotated" -> t * t + 5.0 * (t - (x[(j + 1) % d] - center[(j + 1) % d])).pow(2)
                "multimodal" -> t * t + 0.08 * sin(7 * PI * t).pow(2)
                "plateau" -> floor(abs(t) * 8) / 8
                else -> t * t
            }
        } / k
    }

    private fun checkPoint(sample: DecisionSample) {
        check(space.problem.checkExactRealSample(sample.sample, ExecutionControl { false }) == true)
    }

    fun run(arm: String, report: Path): List<BenchMetric> {
        val meter = SearchMeter(transform, arm, int("scores"), int("width"), int("population"), int("deadline-ms"))
        val records = mutableListOf<String>()
        val metrics = mutableListOf<BenchMetric>()
        fun metric(name: String, value: Double, unit: String, direction: MetricDirection = MetricDirection.LOWER) {
            metrics += BenchMetric("$arm.$name", value, unit, direction)
        }
        if (phase == "loop") {
            val surrogate = when (p["model"]) {
                "forest-ei" -> ForestSurrogate()
                "pilot-ucb" -> pilotGp()
                else -> GaussianProcessSurrogate()
            }
            val optimizer = BayesianOptimizer(transform, meter.timed(surrogate), acquisitionOptimizer = meter,
                acquisitionFactory = if (p["model"] in setOf("gp-ucb", "pilot-ucb")) AcquisitionFactory { c, _ -> ucb(c.model) }
                    else ExpectedImprovement(),
                initialDesign = RandomInitialDesign(1, 0.0), randomSeed = seed,
                outcome = OutcomeSpec(standardize = true, noise = if (noise == 0.0) ObservationNoise.Deterministic else ObservationNoise.Noisy),
                repeatPolicy = RepeatPolicy.Never)
            initial.forEachIndexed { i, x -> optimizer.train(point(x), rewards[i], 1.0) }
            val rng = Random(seed xor 0x2468)
            val baseline = initial.minOf(::loss)
            var best = baseline
            var total = 0.0
            var count = 0
            val budget = int("budget")
            var target = 0.0
            while (count < budget) {
                val q = min(int("batch"), budget - count)
                val trials = meter.measure { optimizer.suggest(q) }
                check(trials.size == q) { "Incomplete batch at $count, ${trials.termination}" }
                for (trial in trials) {
                    checkPoint(trial.sample)
                    val x = trial.sample.sample.reals
                    val truth = loss(x)
                    optimizer.complete(trial.id, -truth + noise * rng.nextDouble(-1.0, 1.0))
                    count++
                    best = min(best, truth)
                    total += best / max(baseline, 1e-9)
                    if (target == 0.0 && best <= baseline * 0.1) target = meter.totalMs
                    if (count in listOf(25, 50, 100)) metric("regret-$count", best, "loss")
                    records += "$count,$truth,$best,${meter.totalMs},${meter.evaluations},${x.joinToString(";")}"
                }
            }
            metric("regret", best, "loss")
            metric("area", total / budget, "normalized-loss")
            metric("hit-target", if (target > 0) 1.0 else 0.0, "indicator", MetricDirection.HIGHER)
            if (target > 0) metric("target-ms", target, "ms")
            if (p["recommend"] == "true") {
                val search = BoxAcquisitionOptimizer(transform, evaluations = 448)
                val start = System.nanoTime()
                val choice = optimizer.recommendOrThrow(search)
                metric("recommend-ms", (System.nanoTime() - start) / 1e6, "ms")
                checkPoint(choice)
                metric("recommend-regret", loss(choice.sample.reals), "loss")
            }
        } else {
            val acq = if (phase == "cheap") PointwiseAcquisition { x ->
                DenseVector.of(DoubleArray(x.rows) { i -> -loss(DoubleArray(d) { j -> x[i, j] }) })
            } else fitted
            val anchors = if (p["anchors"] == "true") initial.map { point(it).sample } else emptyList()
            val request = AcquisitionRequest(Context.Empty, anchors, anchors)
            val probes = listOf(DoubleArray(d), DoubleArray(d) { 1.0 }, DoubleArray(d) { 0.42 }, initial.first())
            val values = acq.evaluate(DenseMatrix.ofRows(probes.toTypedArray()))
            Files.writeString(report.resolve("$arm-probes.txt"), values.toDoubleArray().joinToString("\n"))
            repeat(int("warmup")) { meter.measure { meter.maximize(acq, request, Random(-it - 1)) } }
            meter.reset()
            val scores = DoubleArray(int("samples")) { i ->
                val result = meter.measure { meter.maximize(acq, request, Random(seed + i)) }
                val best = requireNotNull(result.sample)
                checkPoint(best)
                val x = transform.encode(best).toDoubleArray()
                val value = acq.evaluate(DenseMatrix.ofRows(arrayOf(x)))[0]
                check(value.isFinite())
                records += "$i,$value,$value,${meter.totalMs},${meter.evaluations},${x.joinToString(";")}"
                value
            }
            metric("score", scores.average(), "acquisition", MetricDirection.HIGHER)
        }
        Files.write(report.resolve("$arm.csv"), listOf("step,value,best,cumulative_ms,scored,coordinates") + records)
        meter.report(report, metrics)
        return metrics
    }
}

/** One arm owns its caches, random stream and counters. No I/O inside timed calls. */
private class SearchMeter(
    private val projection: SearchTransform,
    private val arm: String,
    budget: Int,
    width: Int,
    population: Int,
    private val deadlineMs: Int,
) : AcquisitionOptimizer {
    // At a soft deadline the last batch counts in full. Only unanchored unit boxes
    // use this probe, so all scored rows are eligible, including the first batch.
    private class DeadlineReached : RuntimeException(null, null, false, false)
    private val firstBatchMs = mutableListOf<Double>()
    private val session = HybridDescentSession.klause(projection.space, candidateBatchSize = 64, poolCapacity = 256)
    private var witnessNs = 0L
    private val general = LocalAndRandomSearch(projection, WitnessSearch { request, rng ->
        val start = System.nanoTime()
        session.witnesses(request, rng).also { witnessNs += System.nanoTime() - start }
    })
    private val seeded = if (arm == "seeded") KlauseAcquisitionOptimizer(projection, evaluations = budget, batchSize = width) else null
    private val dense = if (arm == "general" || seeded != null) null else BoxAcquisitionOptimizer(projection,
        BoxSearchStrategy.entries.single { it.name.equals(arm, ignoreCase = true) }, budget, width, population, general)
    private val bean = (ManagementFactory.getThreadMXBean() as? com.sun.management.ThreadMXBean)
        ?.takeIf { it.isThreadAllocatedMemorySupported && it.isThreadAllocatedMemoryEnabled }
    private val cpu = ManagementFactory.getThreadMXBean()
        .takeIf { it.isCurrentThreadCpuTimeSupported && it.isThreadCpuTimeEnabled }
    private val collectors = ManagementFactory.getGarbageCollectorMXBeans()
    private var gcStart = 0L
    private val calls = mutableListOf<Double>()
    private val batches = mutableListOf<String>()
    private var bytes = 0L
    private var startNs = 0L
    private var fitNs = 0L
    private var fitCpuNs = 0L
    private var totalCpuNs = 0L
    private var scoreNs = 0L
    private var attempts = 0L
    private var proposals = 0L
    private var backtracks = 0L
    var evaluations = 0L
        private set
    var totalMs = 0.0
        private set

    init { reset() }

    fun reset() {
        calls.clear()
        firstBatchMs.clear()
        batches.clear()
        totalMs = 0.0
        bytes = 0L
        fitNs = 0L
        fitCpuNs = 0L
        totalCpuNs = 0L
        scoreNs = 0L
        witnessNs = 0L
        evaluations = 0L
        attempts = 0L
        proposals = session.proposalCalls
        backtracks = session.backtrackCalls
        gcStart = collectors.sumOf { it.collectionTime }
    }

    fun timed(surrogate: Surrogate) = Surrogate { data, rng ->
        val cpuStart = cpu?.currentThreadCpuTime ?: 0L
        val start = System.nanoTime()
        surrogate.fit(data, rng).also {
            fitNs += System.nanoTime() - start
            fitCpuNs += (cpu?.currentThreadCpuTime ?: 0L) - cpuStart
        }
    }

    fun <T> measure(block: () -> T): T {
        val cpuStart = cpu?.currentThreadCpuTime ?: 0L
        val before = bean?.currentThreadAllocatedBytes ?: 0L
        startNs = System.nanoTime()
        val result = block()
        val elapsed = (System.nanoTime() - startNs) / 1e6
        totalCpuNs += (cpu?.currentThreadCpuTime ?: 0L) - cpuStart
        bytes += (bean?.currentThreadAllocatedBytes ?: 0L) - before
        calls += elapsed
        totalMs += elapsed
        return result
    }

    override fun maximize(acquisition: Acquisition, request: AcquisitionRequest, random: Random): CandidateSelection {
        require(acquisition is PointwiseAcquisition)
        val before = evaluations
        var best = Double.NEGATIVE_INFINITY
        var incumbent: DoubleArray? = null
        val tracked = PointwiseAcquisition { x ->
            val start = System.nanoTime()
            val values = acquisition.evaluate(x)
            val end = System.nanoTime()
            scoreNs += end - start
            evaluations += x.rows
            val index = (0 until values.size).maxBy { values[it] }
            val top = values[index]
            batches += "${calls.size},${(end - startNs) / 1e6},${x.rows},$evaluations,$top"
            if (deadlineMs > 0) {
                if (incumbent == null) firstBatchMs += (end - startNs) / 1e6
                if (top > best) {
                    best = top
                    incumbent = DoubleArray(x.cols) { j -> x[index, j] }
                }
                if (System.nanoTime() - startNs >= deadlineMs * 1_000_000L) throw DeadlineReached()
            }
            values
        }
        val selection = try {
            (seeded ?: dense ?: general).maximize(tracked, request, random)
        } catch (_: DeadlineReached) {
            val result = point(requireNotNull(incumbent))
            check(projection.space.problem.checkExactRealSample(result.sample, ExecutionControl { false }) == true)
            CandidateSelection(result, WitnessTermination.BudgetExhausted, (evaluations - before).toInt())
        }
        check(dense?.lastFallbackReason == null) { "Unexpected fallback: ${dense?.lastFallbackReason}" }
        check(evaluations - before == selection.evaluations.toLong())
        attempts += seeded?.lastAttempts ?: dense?.lastAttempts ?: 0
        return selection
    }

    fun report(report: Path, metrics: MutableList<BenchMetric>) {
        fun metric(name: String, value: Number, unit: String) {
            metrics += BenchMetric("$arm.$name", value.toDouble(), unit)
        }
        val sorted = calls.sorted()
        metric("gc-ms", collectors.sumOf { it.collectionTime } - gcStart, "ms")
        metric("first-ms", calls.first(), "ms")
        metric("elapsed-ms", totalMs, "ms")
        metric("median-ms", (sorted[(sorted.size - 1) / 2] + sorted[sorted.size / 2]) / 2, "ms")
        metric("p95-ms", sorted[ceil(sorted.size * 0.95).toInt() - 1], "ms")
        if (bean != null) metric("bytes-per-call", bytes.toDouble() / calls.size, "bytes")
        if (cpu != null) {
            metric("fit-cpu-ms", fitCpuNs / 1e6, "ms")
            metric("total-cpu-ms", totalCpuNs / 1e6, "ms")
        }
        metric("fit-ms", fitNs / 1e6, "ms")
        metric("score-ms", scoreNs / 1e6, "ms")
        metric("witness-ms", witnessNs / 1e6, "ms")
        metric("evaluations", evaluations, "rows")
        metric("batches", batches.size, "batches")
        metric("proposals", session.proposalCalls - proposals, "calls")
        metric("backtracks", session.backtrackCalls - backtracks, "calls")
        if (deadlineMs > 0) {
            metric("first-batch-ms", firstBatchMs.average(), "ms")
            metric("max-overrun-ms", max(0.0, sorted.last() - deadlineMs), "ms")
            metric("overruns", calls.count { it > deadlineMs }, "calls")
        } else if (dense != null) metric("attempts", attempts, "rows")
        Files.write(report.resolve("$arm-batches.csv"), listOf("call,ms,rows,cumulative_rows,batch_max") + batches)
    }
}
