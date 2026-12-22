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
    return List(d) { id ->
        val domain = space.numericDomains[handles[id]?.name] ?: return null
        if (domain.scale != Scale.Linear || domain.min >= domain.max ||
            !(domain.max - domain.min).isFinite() ||
            domain.min != problem.realLower[id] || domain.max != problem.realUpper[id]
        ) return null
        domain
    }
}

internal fun Sample.representable(box: List<NumericDomain>): Boolean {
    if (numRealVars != box.size || bools.isNotEmpty() || numIntVars != 0 ||
        algebraicReals != null || symbolicReals != null
    ) return false
    val exact = exactReals
    return box.indices.all { id ->
        val x = approximateRealValue(id)
        x in box[id].min..box[id].max && (exact == null || exact[id] == BigFraction.ofDouble(x))
    }
}
