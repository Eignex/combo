package com.eignex.combo.bo

import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.combo.bo.model.GaussianProcessFitting
import com.eignex.combo.bo.model.GaussianProcessModel
import com.eignex.combo.bo.model.GaussianProcessParameters
import com.eignex.combo.bo.model.TrainingKernels
import com.eignex.util.linalg.DenseMatrix
import kotlin.random.Random

/**
 * Fit one length scale for nominal indicators and one for normalized numeric coordinates.
 * A label change flips two indicators. The initial scales of 3 and 1 give a label change
 * roughly the distance of a typical change between two uniform numeric values.
 * Use the same [SearchTransform] as the optimizer and standardize the response.
 */
fun SearchTransform.mixedGaussianProcess(): GaussianProcessSurrogate {
    val indicators = space.coordinates.nominalIndicators.values.flatMap { it.values }.toSet()
    require(indicators.isNotEmpty() && layout.numRealVars > 0) { "Expected nominal and real variables" }
    val groups = List(featureSize) { if (it in indicators) 0 else 1 }
    return GaussianProcessSurrogate(
        GaussianProcessFitting(lengthScaleGroups = groups),
        GaussianProcessConfig(lengthScales = groups.map { if (it == 0) 3.0 else 1.0 }),
    )
}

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
