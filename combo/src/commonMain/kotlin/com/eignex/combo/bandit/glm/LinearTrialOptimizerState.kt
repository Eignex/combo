package com.eignex.combo.bandit.glm

import com.eignex.combo.bo.PendingTrialState
import com.eignex.kumulant.core.StatState
import kotlinx.serialization.Serializable

/**
 * State of a [LinearTrialOptimizer], as returned by [LinearTrialOptimizer.exportState]. The Kumulant
 * regression state is the learned model; observations are not kept, so the state stays bounded.
 * Closed trials and random number streams are not part of it.
 *
 * Encode it with any kotlinx.serialization format whose serializers module includes Kumulant's
 * [statStateModule][com.eignex.kumulant.schema.statStateModule].
 *
 * @property regression State of the Bayesian regression posterior.
 * @property observations Number of successful outcomes recorded.
 * @property pending Reservations awaiting an outcome, in creation order.
 * @property nextTrialId Identifier the next reservation receives.
 * @property rewards State of the optimizer's reward statistic, when it has one.
 */
@Serializable
data class LinearTrialOptimizerState(
    val regression: StatState,
    val observations: Long = 0L,
    val pending: List<PendingTrialState> = emptyList(),
    val nextTrialId: Long = 1L,
    val rewards: StatState? = null,
)
