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
        val expected = covariance(left, right, kernel, parameters).values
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
                        covariance(left, right, kernel, parameters)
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

private class ScaledPoints(val values: DoubleArray, val norms: DoubleArray)

private fun scaled(points: DenseMatrix, scales: List<Double>): ScaledPoints {
    val values = DoubleArray(points.rows * points.cols)
    val norms = DoubleArray(points.rows)
    for (k in scales.indices) {
        val scale = scales[k]
        for (i in 0 until points.rows) {
            val x = points[i, k] / scale
            values[k * points.rows + i] = x
            norms[i] += x * x
        }
    }
    return ScaledPoints(values, norms)
}

internal fun gramCovariance(
    left: DenseMatrix,
    right: DenseMatrix,
    kernel: GaussianKernel,
    parameters: GaussianProcessParameters,
): DenseMatrix {
    val result = DenseMatrix.zero(left.rows, right.rows)
    if (left.rows == 0 || right.rows == 0) return result
    val symmetric = left === right
    val x = scaled(left, parameters.lengthScales)
    val y = if (symmetric) x else scaled(right, parameters.lengthScales)
    if (symmetric) {
        koblas.syrk(left.rows, left.cols, -2.0, x.values, false, 0.0, result.values, lower = true)
    } else {
        koblas.gemm(left.rows, right.rows, left.cols, -2.0, x.values, false, y.values, true, 0.0, result.values)
    }
    for (j in 0 until right.rows) {
        if (symmetric) result[j, j] = parameters.signalVariance
        for (i in (if (symmetric) j + 1 else 0) until left.rows) {
            val norm = x.norms[i] + y.norms[j]
            val square = result[i, j] + norm
            // The Gram identity loses accuracy for nearly coincident rows.
            val distance = if (square.isFinite() && square > 1e-8 * norm) {
                square
            } else {
                scaledSquare(left, i, right, j, parameters.lengthScales)
            }
            val entry = kernelValue(distance, kernel, parameters.signalVariance)
            result[i, j] = entry
            if (symmetric) result[j, i] = entry
        }
    }
    return result
}
