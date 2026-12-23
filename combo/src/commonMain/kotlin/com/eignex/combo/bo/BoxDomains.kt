package com.eignex.combo.bo

import com.eignex.combo.decisions.FeatureEncoder
import com.eignex.combo.decisions.NumericDomain
import com.eignex.combo.decisions.Scale
import com.eignex.klause.solver.Sample
import com.eignex.util.linalg.Vector
import com.eignex.util.numbers.BigFraction

// Native problems have an empty definition even when constrained. Only accept a
// complete schema mapping whose source problem is exactly the declared box.
internal fun boxDomains(projection: FeatureEncoder<Vector>): List<NumericDomain>? {
    if (projection !is SearchTransform) return null
    val space = projection.space
    val problem = space.problem
    val handles = space.coordinates.realHandles
    val d = problem.numRealVars
    if (space.coordinates.schema == null || d == 0 || d != projection.featureSize ||
        problem.numFactors != 0 || handles.size != d || space.numericDomains.size != d ||
        space.contextFloats.isNotEmpty() || space.activeConditions.isNotEmpty() ||
        space.definition.variables.size != d || space.definition.constraints.isNotEmpty() ||
        space.definition.spaces.isNotEmpty() || space.definition.optionalSpaces.isNotEmpty()
    ) return null
    return projection.linearDomains()
}

internal fun SearchTransform.isIndependentMixed(): Boolean {
    val def = space.definition
    val coordinates = space.coordinates
    return coordinates.schema != null && space.problem.numRealVars > 0 &&
        coordinates.nominalIndicators.isNotEmpty() && space.problem.numIntVars == 0 &&
        def.variables.size == coordinates.realHandles.size + coordinates.nominalIndicators.size &&
        def.constraints.isEmpty() && def.context.isEmpty() && def.optionalContext.isEmpty() &&
        def.spaces.isEmpty() && def.optionalSpaces.isEmpty() && def.optionalVariables.isEmpty() &&
        def.multiples.isEmpty() && space.activeConditions.isEmpty() &&
        space.numericDomains.values.all { (it.max - it.min).isFinite() }
}

// Independent log-scaled domains can still draw starts, but cannot use linear moves.
internal fun SearchTransform.mixedLinearDomains(): List<NumericDomain>? =
    if (space.coordinates.nominalIndicators.values.any { it.size > 1 }) linearDomains() else null

// Call only after checking that the schema is an independent box or product of labels and reals.
internal fun SearchTransform.linearDomains(): List<NumericDomain>? {
    val problem = space.problem
    return List(problem.numRealVars) { id ->
        val domain = space.numericDomains[space.coordinates.realHandles[id]?.name] ?: return null
        if (domain.scale != Scale.Linear || domain.min >= domain.max ||
            !(domain.max - domain.min).isFinite() ||
            domain.min != problem.realLower[id] || domain.max != problem.realUpper[id]
        ) return null
        domain
    }
}

internal fun Sample.representable(box: List<NumericDomain>): Boolean {
    if (numRealVars != box.size || numBoolVars != 0 || numIntVars != 0 ||
        algebraicReals != null || symbolicReals != null
    ) return false
    val exact = exactReals
    return box.indices.all { id ->
        val x = approximateRealValue(id)
        x in box[id].min..box[id].max && (exact == null || exact[id] == BigFraction.ofDouble(x))
    }
}
