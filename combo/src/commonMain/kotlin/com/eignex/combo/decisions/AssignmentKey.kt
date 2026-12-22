package com.eignex.combo.decisions

import com.eignex.klause.arithmetic.json.ExactRealJson
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.exactRealValue
import kotlinx.serialization.Serializable

/** Ordered source coordinates, preserving exact integers and symbolic real values. */
@Serializable
internal data class AssignmentKey(val bools: List<Boolean>, val ints: List<String>, val reals: List<String>)

internal fun Sample.assignmentKey(): AssignmentKey = AssignmentKey(
    bools.toList(),
    List(numIntVars) { exactIntValue(it).toString() },
    List(numRealVars) { ExactRealJson.encodeToString(exactRealValue(it)) },
)
