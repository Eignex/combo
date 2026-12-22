package com.eignex.combo.bo.model

import com.eignex.util.linalg.DenseMatrix
import kotlin.test.Test
import kotlin.test.assertEquals

class GramCovarianceTest {
    @Test
    fun `overflow while centering falls back to scaled coordinate differences`() {
        val points = DenseMatrix.wrap(2, 1, doubleArrayOf(Double.MAX_VALUE, -Double.MAX_VALUE))
        val parameters = GaussianProcessParameters(listOf(Double.MAX_VALUE), 1.0, 0.0, 0.0)
        val kernel = GaussianKernel.Matern52

        val expected = directCovariance(points, points, kernel, parameters)
        assertEquals(expected, gramCovariance(points, points, kernel, parameters))
    }

    @Test
    fun `Gram products agree with direct kernels on strided and nearly coincident rows`() {
        val points = DenseMatrix.wrap(
            5,
            2,
            doubleArrayOf(
                Double.NaN, 1e12, 1e12 + 0.001, 1e12 + 2.0, Double.NaN,
                Double.NaN, 1.0, 1.0, 2.0, Double.NaN,
            ),
        ).view(rowOffset = 1, rows = 3)
        val parameters = GaussianProcessParameters(listOf(0.001, 2.0), 1.5, 0.0, 0.0)

        for (kernel in GaussianKernel.entries) {
            for (queries in listOf(points, points.view(rows = 2))) {
                val expected = directCovariance(points, queries, kernel, parameters)
                val actual = gramCovariance(points, queries, kernel, parameters)

                assertEquals(expected, actual)
            }
        }
    }

    @Test
    fun `both Gram products use the feature scales on distinct rows`() {
        val points = DenseMatrix.wrap(3, 2, doubleArrayOf(0.0, 0.2, 0.7, 0.1, 0.4, 1.0))
        val parameters = GaussianProcessParameters(listOf(0.5, 2.0), 1.5, 0.0, 0.0)
        for (kernel in GaussianKernel.entries) {
            for (queries in listOf(points, points.view(rows = 2))) {
                val expected = directCovariance(points, queries, kernel, parameters)
                val actual = gramCovariance(points, queries, kernel, parameters)

                for (i in expected.values.indices) assertEquals(expected.values[i], actual.values[i], 1e-14)
            }
        }
    }
}
