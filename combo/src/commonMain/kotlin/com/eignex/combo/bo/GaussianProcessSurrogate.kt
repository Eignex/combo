package com.eignex.combo.bo

import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.combo.bo.model.GaussianProcessFitting
import com.eignex.combo.bo.model.GaussianProcessModel
import com.eignex.combo.bo.model.GaussianProcessParameters
import com.eignex.combo.bo.model.TrainingKernels
import com.eignex.util.linalg.DenseMatrix
import kotlin.random.Random

/**
 * Exact full-history GP for low-dimensional numeric coordinates. Fits copy inputs and use bounded
 * marginal-likelihood search for covariance parameters. Use SearchTransform and response standardization
 * for numeric BO. Optional fitting policies profile a constant mean, penalize covariance parameters,
 * or split the fitting budget over seeded starts. Unit statistical weights are required;
 * noise variances and replicate rows are explicit.
 * With fixed positive noise and no per-row variances, tuning can extend candidate Cholesky factors
 * for an unchanged feature prefix. The selected posterior always uses a full factorization. Candidate
 * scores can round differently near ties. Each surrogate retains one feature snapshot and parameter
 * keys with up to 16 MiB of factors or 8 MiB of packed noiseless covariance values.
 * Full factorization costs O(n³) time and O(n²) space. Hyperparameter uncertainty is not integrated out.
 *
 * @property config Mean, kernel, observation-noise, and numerical stabilization configuration.
 */
class GaussianProcessSurrogate(val config: GaussianProcessConfig = GaussianProcessConfig()) : Surrogate {
    private val kernels = TrainingKernels()
    private var fittingPolicy = GaussianProcessFitting()

    /** Optional mean estimation, regularization, and search policies. */
    val fitting: GaussianProcessFitting get() = fittingPolicy

    /** Create a GP with explicit fitting policies and the supplied covariance configuration. */
    constructor(
        fitting: GaussianProcessFitting,
        config: GaussianProcessConfig = GaussianProcessConfig(),
    ) : this(config) {
        fittingPolicy = fitting
    }

    // Bind once per optimizer. A surrogate supplied to multiple studies must not retain another layout.
    internal fun forTransform(transform: SearchTransform): GaussianProcessSurrogate {
        if (!transform.isIndependentMixed() || transform.mixedLinearDomains() == null) return this
        val indicators = transform.space.coordinates.nominalIndicators.values.flatMap { it.values }.toSet()
        val groups = List(transform.featureSize) { if (it in indicators) 0 else 1 }
        // Switching a label flips two indicators. Scale it like a typical difference of uniform reals.
        val initial = if (config.lengthScales == null && config.lengthScale == null) {
            config.copy(lengthScales = groups.map { if (it == 0) 3.0 else 1.0 })
        } else {
            config
        }
        return GaussianProcessSurrogate(fitting.copy(lengthScaleGroups = fitting.lengthScaleGroups ?: groups), initial)
    }

    override fun fit(data: TrainingData, random: Random): FittedGaussianProcess =
        FittedGaussianProcess(GaussianProcessModel.fit(data, config, fitting, random, kernels))
}

/**
 * GP posterior conditional on fitted parameters, with latent marginal and joint moments.
 * Conditioning freezes the covariance parameters and mean. It extends the existing Cholesky factor
 * when the augmented history uses the same jitter, with a full factorization on numerical failure.
 * Function draws sample joint latent values lazily and retain them across repeated/reordered queries.
 * Sampling adds numerical stabilization only; first visits to new coordinates determine seeded random
 * assignment order. Each draw is single-threaded and retains sampled points, so its storage and solve cost
 * grow with distinct queries.
 */
class FittedGaussianProcess internal constructor(private val model: GaussianProcessModel) :
    ConditionableSurrogate,
    JointPosteriorSurrogate {
    override val uncertaintyKind: UncertaintyKind = UncertaintyKind.LatentPosterior

    /** Independent fitted parameter snapshot in training-response coordinates. */
    val parameters: GaussianProcessParameters get() = model.parameters.copy(
        lengthScales = model.parameters.lengthScales.toList(),
    )

    /** Log marginal likelihood at the fitted covariance parameters, including numerical stabilization. */
    val logMarginalLikelihood: Double get() = model.logMarginalLikelihood

    /** Candidate-selection score: log marginal likelihood plus log-parameter penalties, with constants omitted. */
    val logFitScore: Double get() = model.logFitScore

    /** Actual diagonal numerical stabilization used in fitting, separate from observation noise. */
    val numericalJitter: Double get() = model.numericalJitter

    override fun predict(features: DenseMatrix): PredictiveMoments = model.predict(features)
    override fun predictJoint(features: DenseMatrix): JointPredictiveMoments = model.predictJoint(features)
    override fun jointPosterior(baseline: DenseMatrix): JointPosterior = model.jointPosterior(baseline)
    override fun condition(temporary: TrainingData): FittedGaussianProcess = FittedGaussianProcess(
        model.condition(temporary),
    )
    override fun drawFunction(random: Random): SampledFunction = model.drawFunction(random)
}
