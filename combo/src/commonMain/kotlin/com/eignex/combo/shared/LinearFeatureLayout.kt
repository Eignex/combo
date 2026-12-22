package com.eignex.combo.shared

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.InteractionHandle
import com.eignex.combo.decisions.SolverCoordinateLayout
import com.eignex.klause.schema.FloatHandle
import com.eignex.klause.schema.NominalHandle

/**
 * Feature index for Klause variables and declared interactions.
 *
 * Layout: `[Boolean coordinates | integer coordinates | real coordinates | interactions]`.
 * Contexts are ordinary solver variables pinned through assumptions for each call.
 * [realHandles] identifies the real coordinates that carry float variables in their
 * declared units; integer slots hold integer variables only.
 * [LinearFeatureProjection] uses the same mapping to construct optimization objectives.
 */
class LinearFeatureLayout internal constructor(
    val numBoolVars: Int,
    val numIntVars: Int,
    /** Number of continuous solver coordinates. */
    val numRealVars: Int,
    /** Float handles indexed by their continuous solver coordinate. */
    val realHandles: Map<Int, FloatHandle>,
    val interactions: List<InteractionHandle>,
) {
    val boolStart: Int = 0
    val intStart: Int = numBoolVars

    /** First continuous feature slot, following the Boolean and integer blocks. */
    val realStart: Int = numBoolVars + numIntVars
    val interactionsStart: Int = realStart + numRealVars

    internal val interactionSlotCount: Map<InteractionHandle, Int> =
        interactions.associateWith { it.nominalSide()?.labels?.size ?: 1 }

    internal val interactionStart: Map<InteractionHandle, Int> = run {
        val out = mutableMapOf<InteractionHandle, Int>()
        var cursor = interactionsStart
        for (h in interactions) {
            out[h] = cursor
            cursor += interactionSlotCount.getValue(h)
        }
        out
    }

    val featureSize: Int = interactionsStart + interactionSlotCount.values.sum()

    companion object {
        fun from(space: CompiledDecisionSpace): LinearFeatureLayout {
            val coordinates = SolverCoordinateLayout(space)
            return LinearFeatureLayout(
                numBoolVars = coordinates.numBoolVars,
                numIntVars = coordinates.numIntVars,
                numRealVars = coordinates.numRealVars,
                realHandles = coordinates.realHandles,
                interactions = space.interactions,
            )
        }
    }
}

internal fun InteractionHandle.nominalSide(): NominalHandle? = when {
    lhs is NominalHandle -> lhs
    rhs is NominalHandle -> rhs
    else -> null
}
