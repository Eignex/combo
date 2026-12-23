package com.eignex.combo.bo.model

import com.eignex.util.linalg.DenseMatrix
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GaussianCovarianceTest {
    @Test
    fun `mixed binary and arbitrary scales match scalar division on padded views`() {
        val scales = listOf(0.25, 0.3, 2.0, Double.fromBits(1L shl 52), Double.MIN_VALUE)
        val points = DenseMatrix.zero(7, scales.size).view(rowOffset = 1, rows = 5)
        for (i in 0 until points.rows) for (j in scales.indices) points[i, j] = scales[j] * (i * 0.3)
        val parameters = GaussianProcessParameters(scales, 1.5, 0.0, 0.0)
        for (queries in listOf(points, points.view(rowOffset = 1, rows = 3))) {
            for (kernel in GaussianKernel.entries) {
                val matrix = directCovariance(points, queries, kernel, parameters)
                for (i in 0 until points.rows) {
                    for (j in 0 until queries.rows) {
                        val square = scaledSquare(points, i, queries, j, scales)
                        assertEquals(kernelValue(square, kernel, 1.5), matrix[i, j])
                    }
                }
            }
        }
    }

    @Test
    fun `opposite finite extremes retain a finite scaled separation`() {
        val parameters = GaussianProcessParameters(listOf(Double.MAX_VALUE), 1.0, 0.0, 0.0)
        val points = DenseMatrix.wrap(2, 1, doubleArrayOf(Double.MAX_VALUE, -Double.MAX_VALUE))

        val matrix = directCovariance(points, points, GaussianKernel.Rbf, parameters)

        assertEquals(exp(-2.0), matrix[1, 0])
        assertEquals(matrix[1, 0], matrix[0, 1])
    }

    @Test
    fun `Matern correlation is bounded before multiplication by the signal variance`() {
        val radius = sqrt(5.0)
        val expected = (1.0 + radius + radius * radius / 3.0) * exp(-radius)
        val value = kernelValue(1.0, GaussianKernel.Matern52, Double.MAX_VALUE)

        assertTrue(value.isFinite())
        assertEquals(expected, value / Double.MAX_VALUE, 1e-15)
    }
}
