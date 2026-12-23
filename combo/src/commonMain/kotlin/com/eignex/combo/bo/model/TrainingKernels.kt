package com.eignex.combo.bo.model

import com.eignex.combo.bo.TrainingData
import com.eignex.kumulant.math.CholeskyFactor
import com.eignex.util.linalg.DenseMatrix
import kotlin.concurrent.Volatile

private const val MAX_KERNELS = 64
private const val MAX_PACKED_VALUES = 1_048_576

// Kumulant factors own a full square matrix. Keep roughly the same number of candidate keys.
private const val MAX_FACTOR_VALUES = 2 * MAX_PACKED_VALUES

/** One generation of candidate factors or noiseless kernels per surrogate. Published snapshots are read-only. */
internal class TrainingKernels {
    @Volatile
    private var previous: Snapshot? = null

    fun begin(data: TrainingData, config: GaussianProcessConfig): Refit? {
        val points = data.features
        // Gram products can round differently as the matrix changes shape.
        if (config.useGramCovariance || points.rows < 2) return null
        val size = points.rows.toLong() * (points.rows - 1) / 2
        if (size > MAX_PACKED_VALUES) return null
        return Refit(data, config, size.toInt())
    }

    inner class Refit(
        private val data: TrainingData,
        private val config: GaussianProcessConfig,
        packedSize: Int,
    ) {
        private val points = data.features
        private val old = previous?.takeIf { it.kernel == config.kernel && it.isPrefixOf(points) }
        private val next = Snapshot(points, config.kernel, packedSize)

        // A single, fixed observation variance makes the complete old diagonal reproducible.
        // Explicit row noise can change with response normalization, so only cache kernels there.
        private val useFactors = config.hyperparameterTrials > 0 && !config.learnNoise &&
            config.noiseVariance > 0.0 && next.factorCapacity > 0 &&
            data.noiseVariances?.let { values -> (0 until values.size).all { values[it].isNaN() } } != false

        fun extend(parameters: GaussianProcessParameters): Pair<CholeskyFactor, Double>? {
            if (!useFactors || old == null) return null
            val (factor, jitter) = old.factors[parameters.factorKey()] ?: return null
            return factor.extendTraining(old.points, data, config, parameters, jitter)
        }

        fun rememberFactor(parameters: GaussianProcessParameters, training: Pair<CholeskyFactor, Double>) {
            if (!useFactors) return
            val key = parameters.factorKey()
            if (next.factors.size < next.factorCapacity || key in next.factors) next.factors[key] = training
        }

        /** Returns private storage for Cholesky. Only the lower triangle is defined. */
        fun matrix(parameters: GaussianProcessParameters): DenseMatrix {
            val key = Key(parameters.lengthScales, parameters.signalVariance)
            val result = old?.restore(key, points, parameters)
                ?: directCovariance(points, points, next.kernel, parameters)
            if (!useFactors) next.remember(key, result)
            return result
        }

        fun commit() {
            previous = next
        }
    }

    private data class Key(val scales: List<Double>, val variance: Double, val noise: Double? = null)

    private fun GaussianProcessParameters.factorKey() = Key(lengthScales, signalVariance, noiseVariance)

    private class Snapshot(val points: DenseMatrix, val kernel: GaussianKernel, private val packedSize: Int) {
        val factors = mutableMapOf<Key, Pair<CholeskyFactor, Double>>()
        val factorCapacity = minOf(MAX_KERNELS, MAX_FACTOR_VALUES / (points.rows * points.rows))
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
