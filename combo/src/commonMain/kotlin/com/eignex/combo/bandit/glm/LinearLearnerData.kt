package com.eignex.combo.bandit.glm

import com.eignex.combo.shared.LearnerData
import com.eignex.combo.shared.SlotRemap
import com.eignex.kumulant.stat.regression.glm.LinearRegressionResult
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** Regression snapshot in the original feature layout. Retrain if that layout changes. */
@Serializable
@SerialName("LinearLearnerData")
data class LinearLearnerData(val state: LinearRegressionResult) : LearnerData {
    @Deprecated("Rebuild the regression and retrain when the feature layout changes.")
    override fun remap(slots: SlotRemap): LinearLearnerData =
        throw UnsupportedOperationException("Retrain the regression for the new feature layout.")
}
