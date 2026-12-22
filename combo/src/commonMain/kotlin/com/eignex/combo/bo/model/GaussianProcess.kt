package com.eignex.combo.bo.model

import com.eignex.combo.bo.JointPosterior
import com.eignex.combo.bo.JointPosteriorNumerics
import com.eignex.combo.bo.JointPosteriorPrediction
import com.eignex.combo.bo.JointPredictiveMoments
import com.eignex.combo.bo.PredictiveMoments
import com.eignex.combo.bo.SampledFunction
import com.eignex.combo.bo.TrainingData
import com.eignex.combo.bo.allFinite
import com.eignex.koblas.koblas
import com.eignex.kumulant.math.CholeskyFactor
import com.eignex.kumulant.math.NotPositiveDefinite
import com.eignex.kumulant.math.factorCholesky
import com.eignex.kumulant.math.nextNormal
import com.eignex.kumulant.stat.summary.estimateCorrelatedMean
import com.eignex.kumulant.stat.summary.estimateMean
import com.eignex.util.linalg.DenseMatrix
import com.eignex.util.linalg.DenseVector
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/** Stationary covariance families for numeric search coordinates. */
enum class GaussianKernel {
    /** Matérn covariance with smoothness five halves. */
    Matern52,

    /** Squared exponential covariance. */
    Rbf,
}

/** Exact full-history GP configuration; variance and mean parameters use training-response units. */
data class GaussianProcessConfig(
    /** Covariance family; inputs should use meaningful numeric geometry such as SearchTransform. */
    val kernel: GaussianKernel = GaussianKernel.Matern52,
    /** Initial common length scale when per-feature scales are absent. */
    val lengthScale: Double = 0.25,
    /** Optional initial length scale per coordinate, copied on fit. */
    val lengthScales: List<Double>? = null,
    /** Initial latent function variance. */
    val signalVariance: Double = 1.0,
    /** Observation variance for rows without a supplied noise variance; zero permits exact observations. */
    val noiseVariance: Double = 1e-6,
    /** Fixed constant prior mean; null delegates mean estimation to the fitting policy. */
    val mean: Double? = null,
    /** Covariance candidates after the initial fit; zero fixes supplied covariance parameters. */
    val hyperparameterTrials: Int = 24,
    /** Include unknown observation noise in likelihood search; supplied row variances remain fixed. */
    val learnNoise: Boolean = false,
    /** Initial numerical diagonal stabilization relative to covariance scale, separate from noise. */
    val jitter: Double = 1e-10,
    /** Maximum factorization attempts, increasing numerical jitter tenfold after each failed pivot. */
    val factorizationAttempts: Int = 6,
) {
    init {
        require(lengthScale > 0.0 && lengthScale.isFinite())
        require(lengthScales == null || lengthScales.all { it > 0.0 && it.isFinite() })
        require(signalVariance > 0.0 && signalVariance.isFinite())
        require(noiseVariance >= 0.0 && noiseVariance.isFinite())
        require(mean == null || mean.isFinite())
        require(hyperparameterTrials >= 0 && jitter > 0.0 && jitter.isFinite() && factorizationAttempts > 0)
    }
}

/** Fixed fitted covariance and mean parameters, conditional on which predictions form a GP posterior. */
data class GaussianProcessParameters(
    /** Length scale per numeric coordinate. */
    val lengthScales: List<Double>,
    /** Latent function variance. */
    val signalVariance: Double,
    /** Observation variance used only where a row has no supplied variance. */
    val noiseVariance: Double,
    /** Constant mean frozen for conditioning. */
    val mean: Double,
)

internal class GaussianProcessModel private constructor(
    private val data: TrainingData,
    private val config: GaussianProcessConfig,
    val parameters: GaussianProcessParameters,
    private val factor: CholeskyFactor,
    private val alpha: DoubleArray,
    val numericalJitter: Double,
    val logMarginalLikelihood: Double,
    private val logParameterPenalty: Double,
) {
    val logFitScore: Double get() = logMarginalLikelihood + logParameterPenalty
    private val size get() = data.features.rows
    private val dimensions get() = data.features.cols

    private fun validate(features: DenseMatrix) {
        require(features.cols == dimensions) { "GP feature dimension mismatch" }
        require(features.allFinite()) { "GP features must be finite" }
    }

    private fun cross(features: DenseMatrix): DenseMatrix = covariance(
        data.features,
        features,
        config.kernel,
        parameters,
    )

    fun predict(features: DenseMatrix): PredictiveMoments {
        validate(features)
        val covariance = cross(features)
        val means = DoubleArray(features.rows)
        koblas.gemv(covariance.rows, covariance.cols, 1.0, covariance.values, alpha, 0.0, means, transpose = true)
        for (i in means.indices) means[i] += parameters.mean
        val solved = factor.solveLower(covariance)
        val variances = DoubleArray(features.rows) { column ->
            val start = column * solved.rows
            val square = koblas.dot(solved.rows, solved.values, solved.values, xOffset = start, yOffset = start)
            maxOf(0.0, parameters.signalVariance - square)
        }
        return PredictiveMoments(DenseVector.of(means), DenseVector.of(variances))
    }

    fun predictJoint(features: DenseMatrix): JointPredictiveMoments = jointFeatures(features).first

    private fun jointFeatures(features: DenseMatrix): Pair<JointPredictiveMoments, DenseMatrix> {
        validate(features)
        val cross = cross(features)
        val means = DoubleArray(features.rows)
        koblas.gemv(cross.rows, cross.cols, 1.0, cross.values, alpha, 0.0, means, transpose = true)
        for (i in means.indices) means[i] += parameters.mean
        val solved = factor.solveLower(cross)
        val result = covariance(features, features, config.kernel, parameters)
        koblas.gemm(
            result.rows, result.cols, solved.rows,
            -1.0, solved.values, true, solved.values, false, 1.0, result.values,
        )
        for (i in 0 until result.rows) result[i, i] = maxOf(0.0, result[i, i])
        return JointPredictiveMoments(DenseVector.of(means), result) to solved
    }

    fun jointPosterior(baseline: DenseMatrix): JointPosterior {
        val fixed = baseline.copy()
        val (moments, baselineSolved) = jointFeatures(fixed)
        return object : JointPosteriorNumerics {
            override val baseline = moments
            override val covarianceScale = parameters.signalVariance
            override fun predict(features: DenseMatrix): JointPosteriorPrediction {
                val (candidates, solved) = jointFeatures(features)
                val cross = covariance(fixed, features, config.kernel, parameters)
                koblas.gemm(
                    cross.rows, cross.cols, baselineSolved.rows,
                    -1.0, baselineSolved.values, true, solved.values, false, 1.0, cross.values,
                )
                return JointPosteriorPrediction(candidates, cross)
            }
        }
    }

    fun condition(temporary: TrainingData): GaussianProcessModel {
        validate(temporary.features)
        validateWeights(temporary)
        if (temporary.features.rows == 0) return this
        val joined = DenseMatrix.zero(size + temporary.features.rows, dimensions)
        for (i in 0 until joined.rows) {
            for (j in 0 until dimensions) {
                joined[i, j] = if (i < size) data.features[i, j] else temporary.features[i - size, j]
            }
        }
        val all = TrainingData(
            joined,
            DenseVector.of(data.responses.toDoubleArray() + temporary.responses.toDoubleArray()),
            DenseVector.of(DoubleArray(joined.rows) { 1.0 }),
            DenseVector.of(
                DoubleArray(joined.rows) {
                    if (it < size) {
                        data.noiseVariances?.get(it) ?: Double.NaN
                    } else {
                        temporary.noiseVariances?.get(it - size) ?: Double.NaN
                    }
                },
            ),
        )
        return build(all, config, parameters, retainedPenalty = logParameterPenalty)
    }

    fun drawFunction(random: Random): SampledFunction {
        val generator = Random(random.nextLong())
        val cache = mutableMapOf<List<Double>, Double>()
        var conditioned = this
        return SampledFunction { features ->
            validate(features)
            val keys = List(features.rows) { row ->
                List(dimensions) { column ->
                    features[row, column].let { if (it == 0.0) 0.0 else it }
                }
            }
            val missing = keys.distinct().filter { it !in cache }
            if (missing.isNotEmpty()) {
                val queries = DenseMatrix.zero(missing.size, dimensions)
                for (i in missing.indices) for (j in 0 until dimensions) queries[i, j] = missing[i][j]
                val joint = conditioned.predictJoint(queries)
                val (sampling, _) = stabilized(joint.covariance, config, parameters.signalVariance)
                val normals = DoubleArray(missing.size) { generator.nextNormal() }
                val deviations = DoubleArray(missing.size)
                val lower = sampling.lowerFactor()
                koblas.gemv(lower.rows, lower.cols, 1.0, lower.values, normals, 0.0, deviations)
                val values = DoubleArray(missing.size) { joint.means[it] + deviations[it] }
                missing.forEachIndexed { index, key -> cache[key] = values[index] }
                conditioned = conditioned.condition(
                    TrainingData(
                        queries,
                        DenseVector.of(values),
                        DenseVector.of(DoubleArray(values.size) { 1.0 }),
                        DenseVector.zero(values.size),
                    ),
                )
            }
            DenseVector.of(DoubleArray(keys.size) { cache.getValue(keys[it]) })
        }
    }

    companion object {
        fun fit(
            input: TrainingData,
            config: GaussianProcessConfig,
            fitting: GaussianProcessFitting = GaussianProcessFitting(),
            random: Random = Random(0),
        ): GaussianProcessModel {
            validateWeights(input)
            require(config.lengthScales == null || config.lengthScales.size == input.features.cols)
            val data = TrainingData(
                input.features.copy(),
                DenseVector.of(input.responses.toDoubleArray()),
                DenseVector.of(input.weights.toDoubleArray()),
                input.noiseVariances?.let { DenseVector.of(it.toDoubleArray()) },
            )
            val estimate = if (data.responses.size > 0) estimateMean(data.responses) else null
            val learnNoise = config.learnNoise && (0 until data.responses.size).any {
                data.noiseVariances?.get(it)?.isNaN() ?: true
            }
            val initial = GaussianProcessParameters(
                config.lengthScales?.toList() ?: List(input.features.cols) { config.lengthScale },
                config.signalVariance,
                if (learnNoise) {
                    maxOf(
                        config.noiseVariance,
                        (estimate?.responseVariance ?: config.signalVariance) * 0.01,
                        1e-12,
                    )
                } else {
                    config.noiseVariance
                },
                config.mean ?: estimate?.mean ?: 0.0,
            )
            val noiseCenter = initial.noiseVariance.takeIf { learnNoise }
            fun candidate(parameters: GaussianProcessParameters): GaussianProcessModel = build(
                data,
                config,
                parameters,
                profileMean = config.mean == null &&
                    fitting.meanEstimation == GaussianMeanEstimation.CovarianceWeighted,
                regularization = fitting.regularization,
                noiseCenter = noiseCenter,
            )
            var best = candidate(initial)
            if (data.features.rows == 0) return best
            val coordinates = input.features.cols + 1 + if (learnNoise) 1 else 0
            val total = config.hyperparameterTrials.toLong() + 1
            val starts = if (fitting.search == GaussianHyperparameterSearch.Multistart) {
                minOf(fitting.starts.toLong(), total).toInt()
            } else {
                1
            }
            var origin = initial
            for (start in 0 until starts) {
                val budget = total / starts + if (start < total % starts) 1 else 0
                var local = if (start == 0) {
                    best
                } else {
                    var point = initial
                    repeat(coordinates) { coordinate ->
                        point = perturb(point, coordinate, random.nextDouble(-ln(4.0), ln(4.0)))
                    }
                    candidate(point).also { if (it.logFitScore > best.logFitScore) best = it }
                }
                repeat((budget - 1).toInt()) { trial ->
                    if (trial % 2 == 0) origin = local.parameters
                    val coordinate = (trial / 2) % coordinates
                    val cycle = trial / (2 * coordinates)
                    val step = ln(2.0) / (1 + cycle / 2) * if (trial % 2 == 0) -1.0 else 1.0
                    val proposal = candidate(perturb(origin, coordinate, step))
                    if (proposal.logFitScore > local.logFitScore) local = proposal
                    if (proposal.logFitScore > best.logFitScore) best = proposal
                }
            }
            return best
        }

        private fun validateWeights(data: TrainingData) {
            require(data.weights.toDoubleArray().all { it == 1.0 }) {
                "GP requires unit statistical weights; supply noise variances or independent replicate rows explicitly"
            }
        }

        private fun perturb(
            parameters: GaussianProcessParameters,
            coordinate: Int,
            step: Double,
        ): GaussianProcessParameters {
            val scales = parameters.lengthScales.toMutableList()
            if (coordinate < scales.size) {
                scales[coordinate] = exp((ln(scales[coordinate]) + step).coerceIn(ln(1e-4), ln(1e4)))
                return parameters.copy(lengthScales = scales)
            }
            return if (coordinate == scales.size) {
                parameters.copy(
                    signalVariance = exp((ln(parameters.signalVariance) + step).coerceIn(ln(1e-12), ln(1e12))),
                )
            } else {
                parameters.copy(
                    noiseVariance = exp((ln(parameters.noiseVariance) + step).coerceIn(ln(1e-12), ln(1e12))),
                )
            }
        }

        private fun build(
            data: TrainingData,
            config: GaussianProcessConfig,
            parameters: GaussianProcessParameters,
            profileMean: Boolean = false,
            regularization: GaussianProcessRegularization? = null,
            noiseCenter: Double? = null,
            retainedPenalty: Double = 0.0,
        ): GaussianProcessModel {
            val matrix = covariance(data.features, data.features, config.kernel, parameters)
            for (i in 0 until matrix.rows) {
                matrix[i, i] += data.noiseVariances?.get(
                    i,
                )?.takeUnless { it.isNaN() } ?: parameters.noiseVariance
            }
            val (factor, jitter) = stabilized(matrix, config, parameters.signalVariance)
            val fittedParameters = if (profileMean && data.responses.size > 0) {
                parameters.copy(mean = estimateCorrelatedMean(data.responses, factor).mean)
            } else {
                parameters
            }
            val centered = DoubleArray(data.responses.size) { data.responses[it] - fittedParameters.mean }
            val alpha = factor.solve(centered)
            val quadratic = koblas.dot(alpha.size, centered, alpha)
            val likelihood = if (alpha.isEmpty()) {
                0.0
            } else {
                -0.5 *
                    (
                        quadratic + factor.logDeterminant() + alpha.size * ln(
                            2.0 * PI,
                        )
                        )
            }
            require(likelihood.isFinite() && alpha.all { it.isFinite() }) { "Nonfinite GP fit; rescale responses" }
            val penalty = retainedPenalty + (regularization?.penalty(fittedParameters, noiseCenter) ?: 0.0)
            return GaussianProcessModel(data, config, fittedParameters, factor, alpha, jitter, likelihood, penalty)
        }
    }
}

private fun covariance(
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
            val value = kernelValue(values[start + i], kernel, parameters.signalVariance)
            values[start + i] = value
            if (symmetric) values[i * left.rows + j] = value
        }
    }
    return result
}

private fun kernelValue(square: Double, kernel: GaussianKernel, variance: Double): Double {
    if (!square.isFinite()) return 0.0
    if (kernel == GaussianKernel.Rbf) return variance * exp(-0.5 * square)
    val radius = sqrt(5.0) * sqrt(square)
    if (radius > 745.0) return 0.0
    return variance * (1.0 + radius + radius * radius / 3.0) * exp(-radius)
}

private fun stabilized(
    matrix: DenseMatrix,
    config: GaussianProcessConfig,
    signalVariance: Double,
): Pair<CholeskyFactor, Double> {
    val scale = maxOf(signalVariance, (0 until matrix.rows).maxOfOrNull { matrix[it, it] } ?: signalVariance)
    var jitter = scale * config.jitter
    var failure: NotPositiveDefinite? = null
    repeat(config.factorizationAttempts) {
        val regularized = matrix.copy()
        for (i in 0 until matrix.rows) regularized[i, i] += jitter
        try {
            return regularized.factorCholesky() to jitter
        } catch (error: NotPositiveDefinite) {
            failure = error
            jitter *= 10.0
        }
    }
    throw requireNotNull(failure)
}
