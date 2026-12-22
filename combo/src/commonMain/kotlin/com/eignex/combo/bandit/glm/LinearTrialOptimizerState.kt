package com.eignex.combo.bandit.glm

import com.eignex.kumulant.core.StatState
import kotlinx.serialization.Serializable

/** Checkpoint of a [StreamingLinearOptimizer], including its posterior and observation count. */
typealias StreamingLinearOptimizerState = LinearTrialOptimizerState

/**
 * State of a [LinearTrialOptimizer], as returned by [LinearTrialOptimizer.exportState]. The Kumulant
 * regression state is the learned model; observations and proposals are not kept, so the state
 * stays bounded. Random number streams are not part of it.
 *
 * Encode it with any kotlinx.serialization format whose serializers module includes Kumulant's
 * [statStateModule][com.eignex.kumulant.schema.statStateModule].
 *
 * @property regression State of the Bayesian regression posterior.
 * @property observations Number of successful outcomes recorded.
 * @property rewards State of the optimizer's reward statistic, when it has one.
 */
@Serializable
data class LinearTrialOptimizerState(
    val regression: StatState,
    val observations: Long = 0L,
    val rewards: StatState? = null,
)
