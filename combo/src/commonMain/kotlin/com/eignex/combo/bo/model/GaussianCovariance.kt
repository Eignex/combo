package com.eignex.combo.bo.model

import com.eignex.koblas.koblas
import com.eignex.util.linalg.DenseMatrix
import kotlin.math.exp
import kotlin.math.sqrt

internal fun GaussianProcessConfig.covariance(
    left: DenseMatrix,
    right: DenseMatrix,
    parameters: GaussianProcessParameters,
): DenseMatrix = if (useGramCovariance && left.cols >= 64 && left.rows >= 32 && right.rows >= 32) {
    gramCovariance(left, right, kernel, parameters)
} else {
    directCovariance(left, right, kernel, parameters)
}

internal fun directCovariance(
    left: DenseMatrix,
    right: DenseMatrix,
    kernel: GaussianKernel,
    parameters: GaussianProcessParameters,
): DenseMatrix {
    val result = DenseMatrix.zero(left.rows, right.rows)
    if (left.rows == 0 || right.rows == 0) return result
    val symmetric = left === right
    // Accumulate in feature order, traversing each column contiguously. The
    // result owns its storage, so it can also hold the squared distances.
    val values = result.values
    for (j in 0 until right.rows) {
        val start = j * left.rows
        val first = if (symmetric) j + 1 else 0
        for (column in 0 until left.cols) {
            val scale = parameters.lengthScales[column]
            val x = right[j, column]
            val offset = left.offset + column * left.leadingDimension
            accumulateSquares(left.values, offset + first, x, scale, values, start + first, left.rows - first)
        }
        if (symmetric) values[start + j] = parameters.signalVariance
        for (i in first until left.rows) {
            val square = values[start + i]
            val distance = if (square.isFinite()) square else scaledSquare(left, i, right, j, parameters.lengthScales)
            val value = kernelValue(distance, kernel, parameters.signalVariance)
            values[start + i] = value
            if (symmetric) values[i * left.rows + j] = value
        }
    }
    return result
}

// Keep the inner loop on primitive arrays. A normal power of two has an exact reciprocal,
// so replacing division by multiplication in that case preserves every rounded distance.
private fun accumulateSquares(
    points: DoubleArray,
    offset: Int,
    x: Double,
    scale: Double,
    sums: DoubleArray,
    start: Int,
    count: Int,
) {
    if (scale.toBits() and 0x000f_ffff_ffff_ffffL == 0L) {
        val inverse = 1.0 / scale
        for (i in 0 until count) {
            val distance = (points[offset + i] - x) * inverse
            sums[start + i] += distance * distance
        }
    } else {
        for (i in 0 until count) {
            val distance = (points[offset + i] - x) / scale
            sums[start + i] += distance * distance
        }
    }
}

internal fun kernelValue(square: Double, kernel: GaussianKernel, variance: Double): Double {
    if (!square.isFinite()) return 0.0
    if (kernel == GaussianKernel.Rbf) return variance * exp(-0.5 * square)
    val radius = sqrt(5.0) * sqrt(square)
    if (radius > 745.0) return 0.0
    val correlation = (1.0 + radius + radius * radius / 3.0) * exp(-radius)
    return variance * minOf(1.0, correlation)
}

// Subtraction of opposite finite extremes can overflow before division by a large length scale.
internal fun scaledSquare(
    left: DenseMatrix,
    i: Int,
    right: DenseMatrix,
    j: Int,
    scales: List<Double>,
): Double {
    var sum = 0.0
    for (k in scales.indices) {
        val difference = left[i, k] - right[j, k]
        val distance = if (difference.isFinite()) {
            difference / scales[k]
        } else {
            left[i, k] / scales[k] - right[j, k] / scales[k]
        }
        sum += distance * distance
    }
    return sum
}

private class ScaledPoints(val values: DoubleArray, val norms: DoubleArray)

private fun scaled(points: DenseMatrix, origin: DenseMatrix, scales: List<Double>): ScaledPoints? {
    val values = DoubleArray(points.rows * points.cols)
    val norms = DoubleArray(points.rows)
    for (k in scales.indices) {
        val scale = scales[k]
        // A shared origin keeps distances invariant under large translations of the feature space.
        val center = origin[0, k]
        for (i in 0 until points.rows) {
            val x = (points[i, k] - center) / scale
            values[k * points.rows + i] = x
            norms[i] += x * x
        }
    }
    return if (norms.all { it.isFinite() }) ScaledPoints(values, norms) else null
}

internal fun gramCovariance(
    left: DenseMatrix,
    right: DenseMatrix,
    kernel: GaussianKernel,
    parameters: GaussianProcessParameters,
): DenseMatrix {
    if (left.rows == 0 || right.rows == 0) return DenseMatrix.zero(left.rows, right.rows)
    val symmetric = left === right
    val x = scaled(left, left, parameters.lengthScales) ?: return directCovariance(left, right, kernel, parameters)
    val y = if (symmetric) x else scaled(right, left, parameters.lengthScales)
        ?: return directCovariance(left, right, kernel, parameters)
    val result = DenseMatrix.zero(left.rows, right.rows)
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
            val distance = if (square.isFinite() && square > maxOf(1e-6, 1e-6 * norm)) {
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
