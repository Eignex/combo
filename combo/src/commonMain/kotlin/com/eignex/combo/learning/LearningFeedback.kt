package com.eignex.combo.learning

import com.eignex.combo.decisions.BanditSample
import com.eignex.combo.decisions.Context
import com.eignex.kumulant.core.PairedStat
import com.eignex.kumulant.core.Restorable
import com.eignex.kumulant.core.SeriesStat
import com.eignex.kumulant.core.StatState

internal class LearningFeedback<Input>(
    private val encode: (BanditSample, Context) -> Input,
    private val mean: (Input) -> Double,
    private val record: (Input, Double, Double) -> Unit,
    private val rewards: SeriesStat<*>?,
    private val trainScore: PairedStat<*>?,
    private val testScore: PairedStat<*>?,
) {
    fun predict(sample: BanditSample, context: Context): Double = mean(encode(sample, context))

    fun train(sample: BanditSample, context: Context, reward: Double, weight: Double) =
        record(encode(sample, context), reward, weight)

    fun update(sample: BanditSample, context: Context, reward: Double, weight: Double, onRecorded: () -> Unit = {}) {
        updateEncoded(encode(sample, context), reward, weight, onRecorded)
    }

    fun updateEncoded(input: Input, reward: Double, weight: Double, onRecorded: () -> Unit = {}) {
        rewards?.update(reward, 0L, weight)
        testScore?.update(mean(input), reward, 0L, weight)
        record(input, reward, weight)
        onRecorded()
        trainScore?.update(mean(input), reward, 0L, weight)
    }
}

/** Check that a stat's state is present exactly when the stat is, then validate it. */
internal fun Restorable?.validateOptional(state: StatState?, name: String) {
    require((this == null) == (state == null)) { "$name state does not match the optimizer's $name" }
    if (this != null) validateState(requireNotNull(state))
}
