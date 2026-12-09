package com.eignex.combo.bo

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.ContextState
import com.eignex.combo.decisions.SampleState
import com.eignex.combo.decisions.exportContext
import com.eignex.combo.decisions.restore
import com.eignex.combo.decisions.toState
import com.eignex.combo.shared.assignmentKey
import com.eignex.kumulant.core.Restorable
import com.eignex.kumulant.core.StatState
import kotlinx.serialization.Serializable

/**
 * One successful evaluation in persisted optimizer state.
 *
 * @property sample Evaluated assignment.
 * @property context Context captured when the assignment was suggested or trained.
 * @property reward Finite observed response.
 * @property weight Positive finite observation weight.
 * @property noiseVariance Optional known observation variance in squared reward units.
 */
@Serializable
data class ObservationState(
    val sample: SampleState,
    val context: ContextState = ContextState(),
    val reward: Double,
    val weight: Double = 1.0,
    val noiseVariance: Double? = null,
)

/**
 * A reservation awaiting its outcome in persisted optimizer state. After a restore it can still be
 * completed, failed or cancelled by [id].
 *
 * @property id Trial identifier issued by the optimizer.
 * @property sample Reserved assignment.
 * @property context Context captured when the trial was suggested.
 */
@Serializable
data class PendingTrialState(
    val id: Long,
    val sample: SampleState,
    val context: ContextState = ContextState(),
)

/**
 * State of a [BayesianOptimizer], as returned by [BayesianOptimizer.exportState]: the observation
 * history the surrogate is refit from, the reservations still awaiting an outcome and the next trial
 * identifier. Closed trials, fitted models and random number streams are not part of it.
 *
 * Encode it with any kotlinx.serialization format whose serializers module includes Kumulant's
 * [statStateModule][com.eignex.kumulant.schema.statStateModule], which decodes the reward and score
 * statistics' states.
 *
 * @property observations Training history in insertion order.
 * @property pending Reservations awaiting an outcome, in creation order.
 * @property nextTrialId Identifier the next reservation receives.
 * @property rewards State of the optimizer's reward statistic, when it has one.
 * @property trainScore State of the optimizer's train scorer, when it has one.
 * @property testScore State of the optimizer's test scorer, when it has one.
 */
@Serializable
data class BayesianOptimizerState(
    val observations: List<ObservationState> = emptyList(),
    val pending: List<PendingTrialState> = emptyList(),
    val nextTrialId: Long = 1L,
    val rewards: StatState? = null,
    val trainScore: StatState? = null,
    val testScore: StatState? = null,
)

internal fun Study.exportPending(): List<PendingTrialState> = trials.filter { it.status == TrialStatus.Pending }.map {
    PendingTrialState(it.id, it.sample.sample.toState(), space.exportContext(it.context, it.sample.sample))
}

/** Rebuild pending trials, checking identifiers, coordinates and distinct reservations. */
internal fun CompiledDecisionSpace.restorePending(pending: List<PendingTrialState>, nextTrialId: Long): List<Trial> {
    require(nextTrialId >= 1L) { "nextTrialId must be positive" }
    require(pending.all { it.id in 1L until nextTrialId }) { "pending trial identifiers must lie below nextTrialId" }
    require(pending.map { it.id }.toSet().size == pending.size) { "pending trial identifiers must be distinct" }
    val trials = pending.map {
        val (sample, context) = restore(it.sample, it.context)
        Trial(it.id, com.eignex.combo.decisions.BanditSample(sample), context)
    }
    require(trials.map { it.sample.sample.assignmentKey() }.toSet().size == trials.size) {
        "pending trials must reserve distinct assignments"
    }
    return trials.sortedBy { it.id }
}

internal fun Observation.toState(space: CompiledDecisionSpace): ObservationState = ObservationState(
    sample.sample.toState(),
    space.exportContext(context, sample.sample),
    reward,
    weight,
    noiseVariance,
)

internal fun CompiledDecisionSpace.restore(state: ObservationState): Observation {
    val (sample, context) = restore(state.sample, state.context)
    return Observation(
        com.eignex.combo.decisions.BanditSample(sample),
        context,
        state.reward,
        state.weight,
        state.noiseVariance,
    )
}

/** Check that a stat's state is present exactly when the stat is, then validate it. */
internal fun Restorable?.validateOptional(state: StatState?, name: String) {
    require((this == null) == (state == null)) { "$name state does not match the optimizer's $name" }
    if (this != null) validateState(requireNotNull(state))
}
