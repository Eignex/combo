package com.eignex.combo.bo

import com.eignex.combo.bo.model.GaussianHyperparameterSearch
import com.eignex.combo.bo.model.GaussianKernel
import com.eignex.combo.bo.model.GaussianMeanEstimation
import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.combo.bo.model.GaussianProcessFitting
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.DenseVector
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GaussianProcessRefitTest {
    private fun history(n: Int, dimensions: Int = 3, shift: Double = 0.0) = TrainingData(
        DenseMatrix.ofRows(Array(n) { i -> DoubleArray(dimensions) { j -> (i * (j + 1) % 17) / 17.0 } }),
        DenseVector.of(DoubleArray(n) { i -> (i % 5) * (1.0 + shift) - shift }),
        DenseVector.of(DoubleArray(n) { 1.0 }),
        DenseVector.of(DoubleArray(n) { i -> if (i % 2 == 0) 0.01 + shift else Double.NaN }),
    )

    private fun checkRefit(gp: GaussianProcessSurrogate, data: TrainingData, seed: Int = 1): FittedGaussianProcess {
        val fresh = GaussianProcessSurrogate(gp.fitting, gp.config).fit(data, Random(seed))
        val refit = gp.fit(data, Random(seed))
        assertEquals(fresh.parameters, refit.parameters)
        assertEquals(fresh.logMarginalLikelihood, refit.logMarginalLikelihood)
        assertEquals(fresh.logFitScore, refit.logFitScore)
        assertEquals(fresh.numericalJitter, refit.numericalJitter)
        val queries = history(4, data.features.cols).features
        val expected = fresh.predictJoint(queries)
        val actual = refit.predictJoint(queries)
        assertContentEquals(expected.means.toDoubleArray(), actual.means.toDoubleArray())
        assertContentEquals(expected.covariance.values, actual.covariance.values)
        return refit
    }

    @Test
    fun `incremental candidate search returns a freshly factored posterior`() {
        val fitting = GaussianProcessFitting(meanEstimation = GaussianMeanEstimation.CovarianceWeighted)
        for (kernel in GaussianKernel.entries) {
            val gp = GaussianProcessSurrogate(fitting, GaussianProcessConfig(kernel = kernel))
            for ((step, n) in listOf(6, 7, 9, 10, 10, 13).withIndex()) {
                val rows = history(n, shift = 0.1 * step)
                checkRefit(gp, TrainingData(rows.features, rows.responses, rows.weights))
            }
        }
    }

    @Test
    fun `a changed prefix or observed noise invalidates candidate factors`() {
        val gp = GaussianProcessSurrogate()
        val rows = history(12)
        val data = TrainingData(rows.features, rows.responses, rows.weights)
        val before = checkRefit(gp, data)
        val queries = history(5).features
        val prediction = before.predict(queries)
        rows.features[1, 0] = 0.91
        checkRefit(gp, data)
        checkRefit(gp, rows)
        checkRefit(gp, data)
        assertContentEquals(prediction.means.toDoubleArray(), before.predict(queries).means.toDoubleArray())
    }

    @Test
    fun `appends and response or noise changes agree exactly with independent fits`() {
        val fitting = GaussianProcessFitting(
            meanEstimation = GaussianMeanEstimation.CovarianceWeighted,
            search = GaussianHyperparameterSearch.Multistart,
        )
        for (kernel in GaussianKernel.entries) {
            val gp = GaussianProcessSurrogate(fitting, GaussianProcessConfig(kernel = kernel, learnNoise = true))
            for ((seed, n) in listOf(8, 9, 12, 12, 4, 17).withIndex()) {
                checkRefit(gp, history(n, shift = 0.1 * seed), seed)
            }
            checkRefit(gp, history(18, dimensions = 2))
        }
    }

    @Test
    fun `changed coordinates and scales invalidate old kernels and preserve fitted snapshots`() {
        val scales = mutableListOf(0.3, 0.4, 0.5)
        val gp = GaussianProcessSurrogate(GaussianProcessConfig(lengthScales = scales, hyperparameterTrials = 0))
        val input = history(8)
        val original = checkRefit(gp, input)
        val queries = history(3).features
        val before = original.predict(queries)
        input.features[6, 2] += 1.0
        checkRefit(gp, input)
        scales[1] = 0.9
        checkRefit(gp, input)
        val after = original.predict(queries)
        assertContentEquals(before.means.toDoubleArray(), after.means.toDoubleArray())
        assertContentEquals(before.variances.toDoubleArray(), after.variances.toDoubleArray())
    }

    @Test
    fun `jitter retries on replicated rows never carry over to the next fit`() {
        val config = GaussianProcessConfig(noiseVariance = 0.0, jitter = 1e-18, hyperparameterTrials = 0)
        val gp = GaussianProcessSurrogate(config)
        val data = history(3)
        val repeated = TrainingData(DenseMatrix.zero(3, 3), DenseVector.zero(3), data.weights)
        assertTrue(checkRefit(gp, repeated).numericalJitter > config.jitter)
        val noisy = TrainingData(repeated.features, repeated.responses, repeated.weights, data.weights)
        assertEquals(2.0 * config.jitter, checkRefit(gp, noisy).numericalJitter)
        assertTrue(checkRefit(gp, repeated).numericalJitter > config.jitter)
    }
}
