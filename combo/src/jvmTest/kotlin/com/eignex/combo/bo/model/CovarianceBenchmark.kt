package com.eignex.combo.bo.model

import com.eignex.koblas.koblas
import com.eignex.util.linalg.DenseMatrix
import com.sun.management.ThreadMXBean
import java.lang.management.ManagementFactory
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

internal object CovarianceBenchmark {
    @Volatile
    private var sink: DenseMatrix? = null

    @JvmStatic
    fun main(args: Array<String>) {
        val clock = ManagementFactory.getThreadMXBean() as ThreadMXBean
        check(clock.isCurrentThreadCpuTimeSupported && clock.isThreadCpuTimeEnabled)
        check(clock.isThreadAllocatedMemorySupported && clock.isThreadAllocatedMemoryEnabled)
        System.err.println("Koblas backend ${koblas.name}, JVM ${Runtime.version()}")
        println("kernel,history,dimensions,queries,round,method,cpu_ns,bytes,max_diff")
        for (history in listOf(32, 128, 512)) {
            for (dimensions in listOf(8, 64)) {
                for (queries in listOf(0, 32)) {
                    for (kernel in GaussianKernel.entries) {
                        compare(history, dimensions, queries, kernel, clock)
                    }
                }
            }
        }
    }

    private fun compare(history: Int, dimensions: Int, queries: Int, kernel: GaussianKernel, clock: ThreadMXBean) {
        val random = Random(139)
        fun points(n: Int) = DenseMatrix.wrap(n, dimensions, DoubleArray(n * dimensions) { random.nextDouble() })
        val left = points(history)
        val right = if (queries == 0) left else points(queries)
        for (k in 0 until dimensions) right[1, k] = left[0, k] + 1e-10
        val scales = List(dimensions) { (0.25 + it % 4 * 0.05) * sqrt(dimensions.toDouble()) }
        val parameters = GaussianProcessParameters(scales, 1.5, 0.0, 0.0)
        val expected = directCovariance(left, right, kernel, parameters).values
        val actual = gramCovariance(left, right, kernel, parameters).values
        val error = expected.indices.maxOf { abs(expected[it] - actual[it]) }
        check(error < 1e-12) { "Maximum absolute covariance error $error" }
        val count = maxOf(1, 2_000_000 / (history * right.rows * (dimensions + 8)))
        for (round in -6..9) {
            for (arm in 0..1) {
                val gram = (round + arm) % 2 == 0
                val bytes = clock.currentThreadAllocatedBytes
                val start = clock.currentThreadCpuTime
                repeat(count) {
                    sink = if (gram) {
                        gramCovariance(left, right, kernel, parameters)
                    } else {
                        directCovariance(left, right, kernel, parameters)
                    }
                }
                val time = (clock.currentThreadCpuTime - start) / count
                val allocated = (clock.currentThreadAllocatedBytes - bytes) / count
                if (round >= 0) {
                    val method = if (gram) "gram" else "direct"
                    println("$kernel,$history,$dimensions,$queries,$round,$method,$time,$allocated,$error")
                }
            }
        }
    }
}
