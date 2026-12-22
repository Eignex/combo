package com.eignex.combo.bo.model

import com.eignex.util.linalg.DenseMatrix
import kotlin.math.exp
import kotlin.math.sqrt

internal fun covariance(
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
            for (i in first until left.rows) {
                val distance = (left.values[offset + i] - x) / scale
                values[start + i] += distance * distance
            }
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
