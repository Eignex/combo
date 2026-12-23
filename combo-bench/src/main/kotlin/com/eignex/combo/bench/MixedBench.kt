package com.eignex.combo.bench

import com.eignex.lab.bench.*
import kotlinx.serialization.json.*
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.ExperimentalPathApi
import kotlin.io.path.deleteRecursively

/** A paired Combo/Vizier study, or one Combo revision in a paired lab comparison. */
internal object MixedBench {
    private const val archive = "combo-bench/build/vizier/runtime.tar.gz"

    private const val data = "combo-bench/build/yahpo"
    private val hpo = setOf("ranger", "svm", "xgboost")

    fun plan(request: BenchRequest): List<BenchCase> {
        val p = request.parameters
        val study = p.getValue("study")
        val key = if (study == "yahpo") "instance" else "categorical"
        val required = setOf("study", "task", key, "seed", "trials")
        require(study in setOf("mixed", "yahpo") && p.keys - "designer" == required)
        require(p["designer"] in setOf(null, "combo"))
        fun values(key: String) = p.getValue(key).split(',').also { require(it.distinct().size == it.size) }
        val trials = p.getValue("trials").toInt().also { require(it in 2..100) }
        return buildList {
            for (task in values("task")) for (n in values(key)) for (seed in values("seed")) {
                val inputs = mutableListOf(BenchInput(archive, role = "vizier-linux-x86_64"))
                if (study == "yahpo") {
                    require(task in hpo && n.toInt() > 0 && n.toInt().toString() == n)
                    for (file in listOf("model.onnx", "config_space.json", "encoding.json")) {
                        inputs += BenchInput("$data/rbv2_$task/$file", role = "yahpo-$file")
                    }
                } else {
                    require(task in setOf("sphere", "bueche") && n in setOf("5", "10", "15"))
                }
                require(seed.toInt() >= 0 && seed.toInt().toString() == seed)
                val params = p + mapOf("task" to task, key to n, "seed" to seed)
                add(BenchCase("$study/$task/$n/$seed/$trials", params,
                    BenchResources(1, 6144, 7200, setOf("platform:linux", "arch:x86_64")), inputs = inputs))
            }
        }
    }

    @OptIn(ExperimentalPathApi::class)
    fun run(case: BenchCase, context: BenchContext): BenchResult {
        val p = case.parameters
        require(case.copy(attributes = case.attributes - "labInputDigest") == plan(BenchRequest(p)).single())
        val report = Files.createDirectory(context.reportPath())
        val runtime = Files.createTempDirectory(context.outputDirectory, "vizier-")
        val trace = report.resolve("trajectory.jsonl")
        val isHpo = p["study"] == "yahpo"
        val comboOnly = p["designer"] == "combo"
        val taskArgs = if (isHpo) listOf("--instance", p.getValue("instance"), "--data", Path.of(data).toAbsolutePath().toString())
            else listOf("--categorical", p.getValue("categorical"))
        try {
            check(context.process(listOf("tar", "-xzf", archive, "-C", runtime.toString()), "report/extract.log") == 0)
            val args = listOf(
                "$runtime/runtime/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11", "-B", "$runtime/categorical.py",
                p.getValue("task"), "--seeds", p.getValue("seed"),
                "--trials", p.getValue("trials"), "--output", trace.toString(),
                "--classpath", System.getProperty("java.class.path"),
                "--java", Path.of(System.getProperty("java.home"), "bin", "java").toString(),
            ) + taskArgs + when {
                comboOnly -> listOf("--combo-only")
                p.getValue("seed").toInt() % 2 == 0 -> listOf("--pad", "--reuse-optimizer", "--vizier-first")
                else -> listOf("--pad", "--reuse-optimizer")
            }
            val env = mapOf("PYTHONPATH" to "$runtime/packages", "PYTHONNOUSERSITE" to "1", "JAX_PLATFORMS" to "cpu",
                "OMP_NUM_THREADS" to "1", "OPENBLAS_NUM_THREADS" to "1", "MKL_NUM_THREADS" to "1")
            check(context.process(args, "report/driver.log", environment = env) == 0) { "See report/driver.log" }
        } finally {
            runtime.deleteRecursively()
        }
        val rows = Files.readAllLines(trace).map { Json.parseToJsonElement(it).jsonObject }
        val trials = p.getValue("trials").toInt()
        val arms = if (comboOnly) listOf("combo") else listOf("combo", "vizier")
        check(rows.size == arms.size * (trials - 1))
        val metrics = arms.flatMap { arm ->
            val series = rows.filter { it.getValue("arm").jsonPrimitive.content == arm }
            check(series.map { it.getValue("trial").jsonPrimitive.int } == (2..trials).toList())
            if (arm == "combo") check(series.all {
                !it.getValue("repeated").jsonPrimitive.boolean && it.getValue("acquisition_evaluations").jsonPrimitive.int in 1..448
            })
            fun JsonObject.value(key: String) = getValue(key).jsonPrimitive.double
            val initial = series.first().value("initial")
            val losses = listOf(initial) + series.map { it.value("best") }
            check(losses.all { it.isFinite() } && losses.zipWithNext().all { (a, b) -> a >= b })
            val gaps = if (isHpo) losses else {
                val minimum = series.first().value("minimum")
                check(initial > minimum)
                losses.map { (it - minimum) / (initial - minimum) }
            }
            val unit = if (isHpo) "classification-error" else "normalized-regret"
            val metricName = if (isHpo) "error" else "gap"
            buildList {
                fun metric(key: String, value: Double, unit: String) {
                    add(BenchMetric("$arm.$key", value, unit, MetricDirection.LOWER))
                }
                metric("seconds", series.sumOf { it.value("ms") } / 1000, "s")
                metric("repeats", series.count { it.getValue("repeated").jsonPrimitive.boolean }.toDouble(), "count")
                for (n in listOf(25, trials).distinct().filter { it <= trials }) {
                    metric("$metricName-$n", gaps[n - 1], unit)
                    metric("area-$n", gaps.take(n).average(), unit)
                }
            }
        }
        return BenchResult(case.id, metrics = metrics, artifacts = context.artifacts())
    }
}
