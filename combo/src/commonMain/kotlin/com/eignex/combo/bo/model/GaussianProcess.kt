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
    /** Common initial scale unless per-feature scales are set. Null uses 0.25 or the mixed BO geometry. */
    val lengthScale: Double? = null,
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
    /** Use centered Koblas products for at least 64 features and 32 rows on both axes. Uses extra workspace. */
    val useGramCovariance: Boolean = false,
) {
    init {
        require(lengthScale == null || (lengthScale > 0.0 && lengthScale.isFinite()))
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
    private val incremental: Boolean,
) {
    val logFitScore: Double get() = logMarginalLikelihood + logParameterPenalty
    private val size get() = data.features.rows
    private val dimensions get() = data.features.cols

    private fun validate(features: DenseMatrix) {
        require(features.cols == dimensions) { "GP feature dimension mismatch" }
        require(features.allFinite()) { "GP features must be finite" }
    }

    private fun cross(features: DenseMatrix): DenseMatrix = config.covariance(data.features, features, parameters)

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
        val result = config.covariance(features, features, parameters)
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
                val cross = config.covariance(fixed, features, parameters)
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
        joined.view(rows = size).copyFrom(data.features)
        joined.view(rowOffset = size).copyFrom(temporary.features)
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
        return build(all, config, parameters, base = this)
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
            kernels: TrainingKernels? = null,
        ): GaussianProcessModel {
            validateWeights(input)
            require(config.lengthScales == null || config.lengthScales.size == input.features.cols)
            val groups = fitting.lengthScaleGroups?.let { labels ->
                require(labels.size == input.features.cols) { "Expected a length scale group per feature" }
                labels.indices.groupBy { labels[it] }.values.toList()
            }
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
                config.lengthScales?.toList() ?: List(input.features.cols) { config.lengthScale ?: 0.25 },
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
            val refit = kernels?.begin(data, config)
            fun candidate(parameters: GaussianProcessParameters, cache: TrainingKernels.Refit? = refit) = build(
                data,
                config,
                parameters,
                profileMean = config.mean == null &&
                    fitting.meanEstimation == GaussianMeanEstimation.CovarianceWeighted,
                regularization = fitting.regularization,
                noiseCenter = noiseCenter,
                refit = cache,
            )
            var best = candidate(initial)
            if (data.features.rows == 0) return best
            val coordinates = (groups?.size ?: input.features.cols) + 1 + if (learnNoise) 1 else 0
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
                        point = perturb(point, coordinate, random.nextDouble(-ln(4.0), ln(4.0)), groups, initial)
                    }
                    candidate(point).also { if (it.logFitScore > best.logFitScore) best = it }
                }
                repeat((budget - 1).toInt()) { trial ->
                    if (trial % 2 == 0) origin = local.parameters
                    val coordinate = (trial / 2) % coordinates
                    val cycle = trial / (2 * coordinates)
                    val step = ln(2.0) / (1 + cycle / 2) * if (trial % 2 == 0) -1.0 else 1.0
                    val proposal = candidate(perturb(origin, coordinate, step, groups, initial))
                    if (proposal.logFitScore > local.logFitScore) local = proposal
                    if (proposal.logFitScore > best.logFitScore) best = proposal
                }
            }
            // Keep the published posterior on the same arithmetic path as a fresh fit.
            if (best.incremental) {
                best = candidate(best.parameters, null)
                refit?.rememberFactor(best.parameters, best.factor to best.numericalJitter)
            }
            refit?.commit()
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
            groups: List<List<Int>>?,
            initial: GaussianProcessParameters,
        ): GaussianProcessParameters {
            val count = groups?.size ?: parameters.lengthScales.size
            if (coordinate < count) {
                val scales = parameters.lengthScales.toMutableList()
                if (groups == null) {
                    scales[coordinate] = exp((ln(scales[coordinate]) + step).coerceIn(ln(1e-4), ln(1e4)))
                } else {
                    val factor = exp(step)
                    for (i in groups[coordinate]) {
                        val center = initial.lengthScales[i]
                        scales[i] = (scales[i] * factor).coerceIn(
                            maxOf(Double.MIN_VALUE, center / 4.0), minOf(Double.MAX_VALUE, center * 4.0),
                        )
                    }
                }
                return parameters.copy(lengthScales = scales)
            }
            return if (coordinate == count) {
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
            base: GaussianProcessModel? = null,
            refit: TrainingKernels.Refit? = null,
        ): GaussianProcessModel {
            val cached = refit?.extend(parameters)
            val training = cached ?: base?.factor?.extendTraining(
                base.data.features, data, config, parameters, base.numericalJitter,
            ) ?: stabilized(
                config.trainingCovariance(data.features, data, 0, parameters, refit),
                config,
                parameters.signalVariance,
            )
            refit?.rememberFactor(parameters, training)
            val (factor, jitter) = training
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
            val penalty = base?.logParameterPenalty ?: regularization?.penalty(fittedParameters, noiseCenter) ?: 0.0
            return GaussianProcessModel(
                data, config, fittedParameters, factor, alpha, jitter, likelihood, penalty,
                incremental = cached != null,
            )
        }
    }
}

internal fun CholeskyFactor.extendTraining(
    previous: DenseMatrix,
    all: TrainingData,
    config: GaussianProcessConfig,
    parameters: GaussianProcessParameters,
    numericalJitter: Double,
): Pair<CholeskyFactor, Double>? {
    if (size == 0) return null
    // Every diagonal must carry the same jitter as a fresh fit of the augmented data.
    val maxNoise = (0 until all.features.rows).maxOf { all.noiseAt(it, parameters) }
    val jitter = (parameters.signalVariance + maxNoise) * config.jitter
    if (jitter != numericalJitter) return null
    if (all.features.rows == size) return this to jitter
    val added = all.features.view(rowOffset = size)
    val diagonal = config.trainingCovariance(added, all, size, parameters)
    for (i in 0 until diagonal.rows) diagonal[i, i] += jitter
    return try {
        extended(config.covariance(previous, added, parameters), diagonal) to jitter
    } catch (_: NotPositiveDefinite) {
        // Retry from the original jitter schedule on the whole matrix.
        null
    }
}

private fun TrainingData.noiseAt(index: Int, parameters: GaussianProcessParameters): Double =
    noiseVariances?.get(index)?.takeUnless { it.isNaN() } ?: parameters.noiseVariance

private fun GaussianProcessConfig.trainingCovariance(
    features: DenseMatrix,
    data: TrainingData,
    offset: Int,
    parameters: GaussianProcessParameters,
    refit: TrainingKernels.Refit? = null,
): DenseMatrix {
    val matrix = refit?.matrix(parameters) ?: covariance(features, features, parameters)
    for (i in 0 until matrix.rows) matrix[i, i] += data.noiseAt(offset + i, parameters)
    return matrix
}

private fun stabilized(
    matrix: DenseMatrix,
    config: GaussianProcessConfig,
    signalVariance: Double,
): Pair<CholeskyFactor, Double> {
    // The caller supplies a private matrix. Kumulant owns its factor and never mutates the input.
    val diagonal = DoubleArray(matrix.rows) { matrix[it, it] }
    val scale = maxOf(signalVariance, diagonal.maxOrNull() ?: signalVariance)
    var jitter = scale * config.jitter
    var failure: NotPositiveDefinite? = null
    repeat(config.factorizationAttempts) {
        for (i in diagonal.indices) matrix[i, i] = diagonal[i] + jitter
        try {
            return matrix.factorCholesky() to jitter
        } catch (error: NotPositiveDefinite) {
            failure = error
            jitter *= 10.0
        }
    }
    throw requireNotNull(failure)
}
