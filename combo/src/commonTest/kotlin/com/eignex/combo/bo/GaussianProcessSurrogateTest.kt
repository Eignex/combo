package com.eignex.combo.bo

import com.eignex.combo.bo.model.GaussianKernel
import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.combo.bo.model.GaussianProcessFitting
import com.eignex.combo.bo.model.GaussianProcessRegularization
import com.eignex.klause.schema.le
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.DenseVector
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class GaussianProcessSurrogateTest {
    private val fixed = GaussianProcessConfig(
        kernel = GaussianKernel.Rbf,
        lengthScale = 1.0,
        mean = 0.0,
        noiseVariance = 0.0,
        hyperparameterTrials = 0,
        jitter = 1e-12,
    )
    private fun rows(vararg x: Double) = DenseMatrix.ofRows(x.map { doubleArrayOf(it) }.toTypedArray())
    private fun data(x: DenseMatrix, y: DoubleArray, noise: DoubleArray? = null) = TrainingData(
        x,
        DenseVector.of(y),
        DenseVector.of(DoubleArray(y.size) { 1.0 }),
        noise?.let(DenseVector::of),
    )
    private fun fit(data: TrainingData, config: GaussianProcessConfig = fixed) = GaussianProcessSurrogate(
        config,
    ).fit(data, Random(1))

    @Test
    fun `grouped fitting reaches late coordinates and keeps within-group scale ratios`() {
        val x = DenseMatrix.zero(5, 23)
        for (i in 0 until x.rows) {
            x[i, 0] = 1.0
            x[i, 22] = i / 4.0
        }
        val training = data(x, doubleArrayOf(1.0, -1.0, 1.0, -1.0, 1.0))
        val config = GaussianProcessConfig(lengthScales = List(23) { if (it == 21) 2.0 else 1.0 })
        val groups = List(23) { if (it < 21) 7 else 42 }
        val fit = GaussianProcessSurrogate(GaussianProcessFitting(lengthScaleGroups = groups), config)
            .fit(training, Random(1))
        val scales = fit.parameters.lengthScales
        assertEquals(listOf(1.0), scales.take(21).distinct())
        assertTrue(scales[22] in 0.25..0.99)
        assertEquals(2.0 * scales[22], scales[21])
        assertFailsWith<IllegalArgumentException> {
            GaussianProcessSurrogate(GaussianProcessFitting(lengthScaleGroups = groups.drop(1)), config)
                .fit(training, Random(1))
        }
    }

    @Test
    fun `one observation agrees with analytic Gaussian conditioning including joint covariance`() {
        val fitted = fit(data(rows(0.0), doubleArrayOf(2.0), doubleArrayOf(1.0)))
        val marginal = fitted.predict(rows(0.0, 1.0))
        val joint = fitted.predictJoint(rows(0.0, 1.0))
        assertEquals(1.0, marginal.means[0], 1e-10)
        assertEquals(exp(-0.5), marginal.means[1], 1e-10)
        assertEquals(0.5, marginal.variances[0], 1e-10)
        assertEquals(1.0 - 0.5 * exp(-1.0), marginal.variances[1], 1e-10)
        assertEquals(0.5 * exp(-0.5), joint.covariance[0, 1], 1e-10)
        for (i in 0..1) {
            assertEquals(marginal.means[i], joint.means[i])
            assertEquals(marginal.variances[i], joint.covariance[i, i], 1e-12)
        }
    }

    @Test
    fun `training and prediction read only the selected matrix rows`() {
        val padded = rows(Double.NaN, 0.0, 1.0, Double.NaN)
        val view = padded.view(rowOffset = 1, rows = 2)
        val targets = doubleArrayOf(2.0, 3.0)
        val expected = fit(data(rows(0.0, 1.0), targets)).predictJoint(rows(0.0, 1.0))

        val actual = fit(data(view, targets)).predictJoint(view)

        assertEquals(expected.means, actual.means)
        assertEquals(expected.covariance, actual.covariance)
    }

    @Test
    fun `anisotropic kernel matches scalar distances on a strided query view`() {
        val padded = DenseMatrix.ofRows(
            arrayOf(
                doubleArrayOf(Double.NaN, Double.NaN, Double.NaN),
                doubleArrayOf(Double.NaN, -0.5, 1.0),
                doubleArrayOf(Double.NaN, 0.25, 0.0),
                doubleArrayOf(Double.NaN, 0.5, 2.0),
                doubleArrayOf(Double.NaN, Double.NaN, Double.NaN),
            ),
        )
        val query = padded.view(rowOffset = 1, columnOffset = 1, rows = 3, cols = 2)
        val original = query.copy()
        for (kernel in GaussianKernel.entries) {
            val config = fixed.copy(kernel = kernel, signalVariance = 1.5, lengthScales = listOf(0.5, 2.0))
            val prior = fit(data(DenseMatrix.zero(0, 2), doubleArrayOf()), config)
            val joint = prior.predictJoint(query)
            val cross = prior.jointPosterior(query.view(rows = 2)).predict(query).crossCovariance
            for (i in 0 until query.rows) {
                for (j in 0 until query.rows) {
                    val x = (query[i, 0] - query[j, 0]) / 0.5
                    val y = (query[i, 1] - query[j, 1]) / 2.0
                    val square = x * x + y * y
                    val r = sqrt(5.0 * square)
                    val expected = when (kernel) {
                        GaussianKernel.Rbf -> 1.5 * exp(-0.5 * square)
                        GaussianKernel.Matern52 -> 1.5 * (1.0 + r + r * r / 3.0) * exp(-r)
                    }
                    assertEquals(expected, joint.covariance[i, j], 1e-14)
                    if (i < 2) assertEquals(expected, cross[i, j], 1e-14)
                }
            }
        }
        assertEquals(original, query)
    }

    @Test
    fun `prediction leaves fitted factors and borrowed feature storage unchanged`() {
        val query = rows(Double.NaN, 0.9, 0.3, 0.1, Double.NaN).view(rowOffset = 1, rows = 3)
        val original = query.copy()
        val fitted = fit(data(rows(0.0, 0.25, 1.0), doubleArrayOf(-0.5, 1.0, 0.5)))
        val baseline = fitted.jointPosterior(query.view(rows = 1))
        val before = baseline.predict(query).crossCovariance.copy()
        val batch = fitted.predict(query)
        val joint = fitted.predictJoint(query)
        for (i in 0 until query.rows) {
            val scalar = fitted.predict(rows(query[i, 0]))
            assertEquals(scalar.means[0], batch.means[i], 1e-12)
            assertEquals(scalar.variances[0], batch.variances[i], 1e-12)
            assertEquals(joint.covariance[i, i], batch.variances[i], 1e-12)
        }
        assertEquals(before, baseline.predict(query).crossCovariance)
        assertEquals(original, query)
    }

    @Test
    fun `empty training data predicts the configured prior`() {
        val fitted = fit(data(DenseMatrix.zero(0, 1), doubleArrayOf()))
        val joint = fitted.predictJoint(rows(0.0, 1.0))
        assertEquals(listOf(0.0, 0.0), joint.means.toDoubleArray().toList())
        assertEquals(1.0, joint.covariance[0, 0])
        assertEquals(exp(-0.5), joint.covariance[0, 1], 1e-12)
        assertEquals(0.0, fitted.logMarginalLikelihood)
        assertEquals(0, fitted.predict(DenseMatrix.zero(0, 1)).means.size)
    }

    @Test
    fun `known observation noise is separate from latent uncertainty and numerical jitter`() {
        val quiet = fit(data(rows(0.0), doubleArrayOf(2.0), doubleArrayOf(0.01)))
        val noisy = fit(data(rows(0.0), doubleArrayOf(2.0), doubleArrayOf(4.0)))
        assertTrue(quiet.predict(rows(0.0)).means[0] > noisy.predict(rows(0.0)).means[0])
        assertTrue(quiet.predict(rows(0.0)).variances[0] < noisy.predict(rows(0.0)).variances[0])
        assertEquals(0.0, noisy.parameters.noiseVariance)
        val known = fit(data(rows(0.0), doubleArrayOf(2.0), doubleArrayOf(4.0)), fixed.copy(learnNoise = true))
        assertEquals(0.0, known.parameters.noiseVariance)
        assertEquals(noisy.predict(rows(0.0)).means[0], known.predict(rows(0.0)).means[0])
        assertTrue(noisy.numericalJitter < 1e-8)
    }

    @Test
    fun `statistical weights are never interpreted as replicate counts or noise`() {
        assertFailsWith<IllegalArgumentException> {
            fit(TrainingData(rows(0.0), DenseVector.of(doubleArrayOf(1.0)), DenseVector.of(doubleArrayOf(2.0))))
        }
    }

    @Test
    fun `conditioning matches a fixed parameter combined fit and leaves the original model unchanged`() {
        val first = data(rows(0.0), doubleArrayOf(1.0), doubleArrayOf(0.1))
        val fitted = fit(first)
        val before = fitted.predict(rows(0.3)).means[0]
        val conditioned = fitted.condition(data(rows(1.0), doubleArrayOf(3.0), doubleArrayOf(0.2)))
        val combined = fit(data(rows(0.0, 1.0), doubleArrayOf(1.0, 3.0), doubleArrayOf(0.1, 0.2)))
        assertTrue(conditioned.numericalJitter > fitted.numericalJitter)
        assertEquals(combined.numericalJitter, conditioned.numericalJitter)
        val actual = conditioned.predictJoint(rows(0.3, 0.7))
        val expected = combined.predictJoint(rows(0.3, 0.7))
        assertEquals(expected.means.toDoubleArray().toList(), actual.means.toDoubleArray().toList())
        assertEquals(expected.covariance.values.toList(), actual.covariance.values.toList())
        assertEquals(before, fitted.predict(rows(0.3)).means[0])
        assertEquals(fitted.parameters, conditioned.parameters)
    }

    @Test
    fun `block and successive extensions preserve joint predictions and the likelihood`() {
        val x = DoubleArray(70) { sin(it * 0.21) }
        val y = DoubleArray(x.size) { sin(x[it] * 2.0) }
        val noise = DoubleArray(x.size) { if (it % 3 == 0) 0.03 else Double.NaN }
        val padded = rows(Double.NaN, *x, Double.NaN)
        fun block(start: Int, end: Int) = data(
            padded.view(rowOffset = start + 1, rows = end - start),
            y.copyOfRange(start, end),
            noise.copyOfRange(start, end),
        )
        val queries = rows(-0.9, 0.0, 0.65)
        for (kernel in GaussianKernel.entries) {
            val config = fixed.copy(kernel = kernel, noiseVariance = 0.01)
            val fitting = GaussianProcessFitting(regularization = GaussianProcessRegularization())
            val gp = GaussianProcessSurrogate(fitting, config)
            val base = gp.fit(block(0, 64), Random(5))
            val full = gp.fit(block(0, 70), Random(5))
            val expected = full.predictJoint(queries)
            val batch = base.condition(block(64, 70))
            val chained = base.condition(block(64, 66)).condition(block(66, 70))
            for (model in listOf(batch, chained)) {
                assertEquals(full.numericalJitter, model.numericalJitter)
                assertEquals(full.logMarginalLikelihood, model.logMarginalLikelihood, 1e-9)
                assertEquals(full.logFitScore, model.logFitScore, 1e-9)
                val actual = model.predictJoint(queries)
                for (i in 0 until queries.rows) assertEquals(expected.means[i], actual.means[i], 1e-10)
                for (i in expected.covariance.values.indices) {
                    assertEquals(expected.covariance.values[i], actual.covariance.values[i], 1e-10)
                }
            }
        }
    }

    @Test
    fun `singular extension retries the full jitter schedule without changing the base`() {
        val config = fixed.copy(jitter = 1e-18, factorizationAttempts = 6)
        val single = data(rows(0.5), doubleArrayOf(1.0))
        val base = fit(single, config)
        val conditioned = base.condition(single)
        val full = fit(data(rows(0.5, 0.5), doubleArrayOf(1.0, 1.0)), config)

        assertEquals(config.jitter, base.numericalJitter)
        assertTrue(conditioned.numericalJitter > base.numericalJitter)
        assertEquals(full.numericalJitter, conditioned.numericalJitter)
        assertEquals(full.logMarginalLikelihood, conditioned.logMarginalLikelihood)
    }

    @Test
    fun `conditioning an empty prior owns appended inputs and accepts empty updates`() {
        val empty = data(DenseMatrix.zero(0, 1), doubleArrayOf())
        val prior = fit(empty)
        val input = data(rows(0.1), doubleArrayOf(0.8), doubleArrayOf(0.2))
        val fitted = prior.condition(input).condition(empty)
        val before = fitted.predict(rows(0.1)).means[0]
        input.features[0, 0] = 9.0
        (input.responses as DenseVector)[0] = 11.0
        (input.noiseVariances as DenseVector)[0] = 4.0

        assertEquals(before, fitted.predict(rows(0.1)).means[0])
        assertEquals(0.0, prior.predict(rows(0.1)).means[0])
    }

    @Test
    fun `centered Gram predictions agree with direct fits after translating features and conditioning`() {
        val random = Random(107)
        fun points(n: Int) = DenseMatrix.wrap(n, 64, DoubleArray(64 * n) { 1000.0 + random.nextDouble() })
        val x = points(67)
        val y = DoubleArray(x.rows) { sin(x[it, 0]) }
        val original = x.copy()
        val queries = points(35)
        val first = data(x.view(rows = 64), y.copyOfRange(0, 64))
        val added = data(x.view(rowOffset = 64), y.copyOfRange(64, 67))
        for (kernel in GaussianKernel.entries) {
            val config = fixed.copy(kernel = kernel, lengthScale = 3.2, noiseVariance = 1e-6)
            val direct = fit(data(x, y), config)
            val gram = fit(first, config.copy(useGramCovariance = true)).condition(added)
            val expected = direct.predictJoint(queries)
            val actual = gram.predictJoint(queries)

            assertEquals(direct.logMarginalLikelihood, gram.logMarginalLikelihood, 1e-9)
            for (i in 0 until queries.rows) {
                val scalar = gram.predict(queries.view(rowOffset = i, rows = 1))
                assertEquals(expected.means[i], actual.means[i], 1e-10)
                assertEquals(scalar.means[0], actual.means[i], 1e-10)
                assertEquals(scalar.variances[0], actual.covariance[i, i], 1e-10)
            }
            for (i in expected.covariance.values.indices) {
                assertEquals(expected.covariance.values[i], actual.covariance.values[i], 1e-10)
            }
        }
        assertEquals(original, x)
    }

    @Test
    fun `likelihood search improves or retains its initial fit reproducibly`() {
        val x = DoubleArray(4) { it / 3.0 }
        val training = data(rows(*x), DoubleArray(x.size) { sin(5.0 * x[it]) })
        val initial = GaussianProcessConfig(lengthScale = 0.03, hyperparameterTrials = 0, learnNoise = true)
        val baseline = fit(training, initial)
        val optimized = fit(training, initial.copy(hyperparameterTrials = 4))
        assertTrue(optimized.logMarginalLikelihood >= baseline.logMarginalLikelihood)
        assertEquals(optimized.parameters, fit(training, initial.copy(hyperparameterTrials = 4)).parameters)
        assertTrue(optimized.parameters.noiseVariance > 0.0)
    }

    @Test
    fun `fitting captures mutable training and parameter storage`() {
        val training = data(rows(0.0, 1.0), doubleArrayOf(1.0, 3.0))
        val scales = mutableListOf(1.0)
        val fitted = fit(training, fixed.copy(lengthScales = scales))
        val before = fitted.predict(rows(0.3)).means[0]
        training.features[0, 0] = 10.0
        (training.responses as DenseVector)[0] = 10.0
        scales[0] = 10.0
        assertEquals(before, fitted.predict(rows(0.3)).means[0])
    }

    @Test
    fun `duplicate observations and distant finite inputs remain numerically finite`() {
        for (kernel in GaussianKernel.entries) {
            val fitted = fit(data(rows(0.0, 0.0), doubleArrayOf(1.0, 1.0)), fixed.copy(kernel = kernel))
            val prediction = fitted.predict(rows(0.0, 1e308))
            assertTrue(prediction.means.toDoubleArray().all { it.isFinite() })
            assertTrue(prediction.variances.toDoubleArray().all { it.isFinite() && it >= 0.0 })
            assertEquals(fixed.signalVariance, prediction.variances[1])
        }
    }

    @Test
    fun `sampled functions retain cached values across duplicate reordered and incremental queries`() {
        val fitted = fit(data(rows(0.0), doubleArrayOf(1.0), doubleArrayOf(0.1)))
        val draw = fitted.drawFunction(Random(7))
        val first = draw.evaluate(rows(0.2, 0.8, 0.2))
        assertEquals(first[0], first[2])
        val second = draw.evaluate(rows(0.8, 0.5, 0.2))
        assertEquals(first[0], second[2])
        assertEquals(first[1], second[0])
        assertEquals(second[1], draw.evaluate(rows(0.5))[0])
        assertEquals(
            first.toDoubleArray().toList(),
            fitted.drawFunction(Random(7)).evaluate(rows(0.2, 0.8, 0.2)).toDoubleArray().toList(),
        )
    }

    @Test
    fun `joint sampled values preserve posterior cross point dependence`() {
        val fitted = fit(data(DenseMatrix.zero(0, 1), doubleArrayOf()))
        var left = 0.0
        var right = 0.0
        var product = 0.0
        val queries = rows(0.0, 0.4)
        repeat(1500) {
            val values = fitted.drawFunction(Random(it)).evaluate(queries)
            left += values[0]
            right += values[1]
            product += values[0] * values[1]
        }
        val covariance = product / 1500 - left * right / (1500.0 * 1500.0)
        assertEquals(exp(-0.08), covariance, 0.09)
    }

    @Test
    fun `response transforms preserve joint covariance through conditioning and log moments`() {
        val fitted = fit(data(rows(0.0), doubleArrayOf(1.0), doubleArrayOf(0.1)))
        val queries = rows(0.2, 0.8)
        val original = fitted.predictJoint(queries)
        val affine = ResponseTransform(2.0, 3.0).model(fitted)
        val joint = assertNotNull(affine.predictJoint(queries))
        assertEquals(2.0 + 3.0 * original.means[0], joint.means[0], 1e-12)
        assertEquals(9.0 * original.covariance[0, 1], joint.covariance[0, 1], 1e-12)
        val logged = ResponseTransform(2.0, 3.0, logarithmic = true).model(fitted) as LogResponseSurrogate
        val logJoint = assertNotNull(logged.predictLogJoint(queries))
        assertEquals(joint.covariance[0, 1], logJoint.covariance[0, 1])
        val raw = assertNotNull(logged.predictJoint(queries))
        val marginal = logged.predict(queries)
        assertEquals(marginal.variances[0], raw.covariance[0, 0], 1e-10)
        val conditioned = (logged as ConditionableSurrogate).condition(data(rows(1.0), doubleArrayOf(exp(2.0))))
        assertNotNull((conditioned as LogResponseSurrogate).predictLogJoint(queries))
    }

    @Test
    fun `invalid query dimensions or nonfinite coordinates fail before prediction`() {
        val fitted = fit(data(rows(0.0), doubleArrayOf(1.0)))
        assertFailsWith<IllegalArgumentException> { fitted.predict(DenseMatrix.zero(1, 2)) }
        assertFailsWith<IllegalArgumentException> { fitted.predictJoint(rows(Double.NaN)) }
        assertFailsWith<IllegalArgumentException> {
            fitted.condition(
                data(rows(Double.POSITIVE_INFINITY), doubleArrayOf(1.0)),
            )
        }
    }
    private class Rate : com.eignex.combo.decisions.DecisionSpace() {
        val x by floatVar(0.0, 1.0)
        val cap by constraint { x le 0.8 }
    }

    @Test
    fun `GP EI uses frozen pending fantasies without recording invented observations`() {
        val space = Rate().compileSpace()
        val optimizer = BayesianOptimizer(
            SearchTransform(space),
            GaussianProcessSurrogate(fixed),
            acquisitionOptimizer = KlauseAcquisitionOptimizer(
                SearchTransform(space),
                com.eignex.combo.shared.WitnessSearch { request, _ ->
                    val points = (1..6).map { continuousPoint(doubleArrayOf(it / 10.0)).sample }
                        .filter { it !in request.exclude }
                    com.eignex.combo.shared.WitnessBatch(
                        points.take(request.count),
                        com.eignex.combo.shared.WitnessTermination.CountReached,
                    )
                },
                candidateCount = 6,
                localSteps = 0,
            ),
            outcome = OutcomeSpec(standardize = true, noise = ObservationNoise.Noisy),
            initialDesign = RandomInitialDesign(observations = 1, probability = 0.0),
            batchPolicy = SequentialBatchPolicy(FantasyPolicy.PosteriorMean),
        )
        val first = optimizer.suggest(1)[0]
        optimizer.complete(first.id, 2.0, noiseVariance = 0.1)
        val pending = optimizer.suggest(1)[0]
        val fits = optimizer.fitCount
        val batch = optimizer.suggest(3)
        assertEquals(3, batch.size)
        assertEquals(fits, optimizer.fitCount)
        assertEquals(1, optimizer.store.snapshot().observations.size)
        assertEquals(4, optimizer.trials.count { it.status == TrialStatus.Pending })
        assertTrue(batch.none { it.sample == pending.sample })
        for (trial in batch) assertTrue(com.eignex.combo.search.WitnessValidator(space).valid(trial.sample.sample))
    }

    @Test
    fun `conditioning freezes learned mean and covariance parameters`() {
        val fitted = fit(
            data(rows(0.0, 0.5, 1.0), doubleArrayOf(1.0, 3.0, 2.0)),
            GaussianProcessConfig(learnNoise = true),
        )
        val conditioned = fitted.condition(data(rows(0.3), doubleArrayOf(100.0), doubleArrayOf(10.0)))
        assertEquals(fitted.parameters, conditioned.parameters)
    }
}
