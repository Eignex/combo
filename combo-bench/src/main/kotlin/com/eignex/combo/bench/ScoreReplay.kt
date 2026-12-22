package com.eignex.combo.bench

import com.eignex.combo.bo.AcquisitionContext
import com.eignex.combo.bo.ExpectedImprovement
import com.eignex.combo.bo.ForestSurrogate
import com.eignex.combo.bo.GaussianProcessSurrogate
import com.eignex.combo.bo.OutcomeSpec
import com.eignex.combo.bo.TrainingData
import com.eignex.combo.bo.model.GaussianKernel
import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.DenseVector
import java.lang.management.ManagementFactory
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

/** Replay identical queries, independent of proposal generation, exclusions and fitting. */
internal object ScoreReplay {
    private val widths = listOf(1, 4, 8, 12, 16, 32, 48, 64)

    fun run() {
        val clock = ManagementFactory.getThreadMXBean() as? com.sun.management.ThreadMXBean
        check(clock != null && clock.isCurrentThreadCpuTimeSupported && clock.isThreadCpuTimeEnabled &&
            clock.isThreadAllocatedMemorySupported && clock.isThreadAllocatedMemoryEnabled) {
            "Score replay requires JVM calling-thread CPU and allocation counters"
        }
        val rng = Random(42)
        val dimensions = 8
        fun points(n: Int) = Array(n) { DoubleArray(dimensions) { rng.nextDouble() } }
        val queries = points(768)
        println("model,history,round,width,cpu_ns_row,bytes_row,max_diff")
        for (n in listOf(32, 128)) {
            val x = points(n)
            val y = DoubleArray(n) { i -> -x[i].sumOf { (it - 0.3).pow(2) } }
            val data = TrainingData(DenseMatrix.ofRows(x), DenseVector.of(y), DenseVector.of(DoubleArray(n) { 1.0 }))
            val gp = GaussianProcessSurrogate(GaussianProcessConfig(kernel = GaussianKernel.Rbf,
                lengthScale = 0.4 * sqrt(dimensions.toDouble()), mean = 0.0, hyperparameterTrials = 0))
            for ((name, surrogate) in listOf("gp" to gp, "forest" to ForestSurrogate())) {
                val model = surrogate.fit(data, Random(1))
                val ei = ExpectedImprovement().create(AcquisitionContext(model, y.max(), OutcomeSpec()), Random(1))
                val reference = ei.evaluate(DenseMatrix.ofRows(queries))
                for (round in -4..6) {
                    for (width in widths.shuffled(Random(round))) {
                        val output = DoubleArray(queries.size)
                        val bytes = clock.currentThreadAllocatedBytes
                        val start = clock.currentThreadCpuTime
                        for (i in queries.indices step width) {
                            val scores = ei.evaluate(DenseMatrix.ofRows(Array(width) { queries[i + it] }))
                            for (j in 0 until width) output[i + j] = scores[j]
                        }
                        val cpu = (clock.currentThreadCpuTime - start) / queries.size
                        val allocated = (clock.currentThreadAllocatedBytes - bytes) / queries.size
                        val error = output.indices.maxOf { abs(reference[it] - output[it]) }
                        check(error < 1e-8) { "Inconsistent $name scoring at width $width, max difference $error" }
                        println("$name,$n,$round,$width,$cpu,$allocated,$error")
                    }
                }
            }
        }
    }
}
