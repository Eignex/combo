package com.eignex.combo.bo.model

import com.eignex.util.linalg.DenseMatrix
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GaussianCovarianceTest {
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
