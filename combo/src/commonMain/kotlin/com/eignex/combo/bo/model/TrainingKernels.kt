package com.eignex.combo.bo.model

import com.eignex.util.linalg.DenseMatrix
import kotlin.concurrent.Volatile

private const val MAX_KERNELS = 64
private const val MAX_PACKED_VALUES = 1_048_576

/** One generation of noiseless training kernels per surrogate. Published snapshots are read-only. */
internal class TrainingKernels {
    @Volatile
    private var previous: Snapshot? = null

    fun begin(points: DenseMatrix, config: GaussianProcessConfig): Refit? {
        // Gram products can round differently as the matrix changes shape.
        if (config.useGramCovariance || points.rows < 2) return null
        val size = points.rows.toLong() * (points.rows - 1) / 2
        if (size > MAX_PACKED_VALUES) return null
        return Refit(points, config.kernel, size.toInt())
    }

    inner class Refit(points: DenseMatrix, kernel: GaussianKernel, packedSize: Int) {
        private val old = previous?.takeIf { it.kernel == kernel && it.isPrefixOf(points) }
        private val next = Snapshot(points, kernel, packedSize)

        /** Returns private storage for Cholesky. Only the lower triangle is defined. */
        fun matrix(parameters: GaussianProcessParameters): DenseMatrix {
            val key = Key(parameters.lengthScales, parameters.signalVariance)
            val points = next.points
            val result = old?.restore(key, points, parameters)
                ?: directCovariance(points, points, next.kernel, parameters)
            next.remember(key, result)
            return result
        }

        fun commit() {
            previous = next
        }
    }

    private data class Key(val scales: List<Double>, val variance: Double)

    private class Snapshot(val points: DenseMatrix, val kernel: GaussianKernel, private val packedSize: Int) {
        private val entries = mutableMapOf<Key, DoubleArray>()
        private val capacity = minOf(MAX_KERNELS, MAX_PACKED_VALUES / packedSize)

        fun isPrefixOf(current: DenseMatrix): Boolean {
            // For a large append, a fresh symmetric computation is cheaper than the cross product.
            if (points.cols != current.cols || current.rows !in points.rows..2 * points.rows) return false
            for (j in 0 until points.cols) {
                for (i in 0 until points.rows) {
                    if (points[i, j] != current[i, j]) return false
                }
            }
            return true
        }

        fun remember(key: Key, matrix: DenseMatrix) {
            // Only the strict lower triangle is needed. Noise and jitter are fresh on every fit.
            if (entries.size >= capacity || key in entries) return
            val packed = DoubleArray(packedSize)
            var offset = 0
            for (j in 0 until points.rows) {
                val start = j * points.rows + j + 1
                matrix.values.copyInto(packed, offset, start, (j + 1) * points.rows)
                offset += points.rows - j - 1
            }
            entries[key] = packed
        }

        fun restore(key: Key, current: DenseMatrix, parameters: GaussianProcessParameters): DenseMatrix? {
            val packed = entries[key] ?: return null
            val n = current.rows
            val result = DenseMatrix.zero(n, n)
            var offset = 0
            for (j in 0 until points.rows) {
                val end = offset + points.rows - j - 1
                packed.copyInto(result.values, j * n + j + 1, offset, end)
                offset = end
            }
            if (n > points.rows) {
                val added = current.view(rowOffset = points.rows)
                val cross = directCovariance(current, added, kernel, parameters)
                for (j in 0 until added.rows) {
                    val row = points.rows + j
                    for (i in 0 until row) result[row, i] = cross[i, j]
                }
            }
            for (i in 0 until n) result[i, i] = parameters.signalVariance
            return result
        }
    }
}
