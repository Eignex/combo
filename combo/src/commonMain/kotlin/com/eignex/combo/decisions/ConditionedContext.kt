package com.eignex.combo.decisions

import com.eignex.klause.compile.CompiledSchema
import com.eignex.klause.factor.arithmetic.ExactLinear
import com.eignex.klause.factor.arithmetic.ExactRealEquality
import com.eignex.klause.factor.arithmetic.Linear
import com.eignex.klause.ir.LinearOp
import com.eignex.klause.ir.Problem
import com.eignex.klause.ir.SourceRealId
import com.eignex.klause.ir.Term
import com.eignex.klause.schema.FloatHandle
import com.eignex.util.numbers.BIG_ONE
import com.eignex.util.numbers.BigFraction
import com.eignex.util.numbers.fitsLong

/** A row-only rewrite keeps every coordinate; drop the temporary problem's frame before original decoding. */
internal fun com.eignex.klause.solver.Sample.unframed(): com.eignex.klause.solver.Sample =
    com.eignex.klause.solver.Sample(
        bools,
        if (exactInts?.any { !it.fitsLong() } == true) longArrayOf() else ints,
        reals,
        exactReals = exactReals,
        exactInts = exactInts,
        algebraicReals = algebraicReals,
        symbolicReals = symbolicReals,
    )

/** Add native real equality rows without changing any solver coordinate or model feature index. */
fun CompiledDecisionSpace.conditionedProblem(context: Context): Problem {
    if (context === Context.Empty) return problem
    val pinned = coordinates.pinFloats(
        contextFloats.associate { it.klauseHandle to context[it] } + context.nativeReals.map { (id, value) ->
            val handle = coordinates.realHandles[id]
            requireNotNull(handle) { "unknown real column $id" }
            handle to value
        },
    )
    val rows = context.exactInts.map { (id, value) ->
        require(id in 0 until problem.numIntVars) { "unknown integer $id" }
        ExactLinear.of(
            intArrayOf(Term.ofIntVar(id)),
            listOf(BigFraction.ONE),
            LinearOp.EQ,
            BigFraction.of(value, BIG_ONE),
        )
    } + context.exactReals.map { (id, value) ->
        require(id in 0 until problem.numRealVars) { "unknown real $id" }
        ExactLinear.of(intArrayOf(Term.ofRealVar(id)), listOf(BigFraction.ONE), LinearOp.EQ, value)
    } + context.exactRealValues.map { (id, value) ->
        require(id in 0 until problem.numRealVars) { "unknown real $id" }
        ExactRealEquality(SourceRealId(id), value)
    }
    return if (rows.isEmpty()) {
        pinned
    } else {
        pinned.withFactors(
            pinned.factors.toList() + rows,
            pinned.impliedFactorMask?.copyOf(pinned.factors.size + rows.size),
        )
    }
}

/** Solve-time real pins shared by decision contexts and assignment validation. */
fun CompiledSchema.pinFloats(values: Map<FloatHandle, Double>): Problem = DecisionCoordinates.of(this).pinFloats(values)

/** Add native equality rows over either schema or native problem coordinates. */
fun DecisionCoordinates.pinFloats(values: Map<FloatHandle, Double>): Problem {
    val rows = values.map { (handle, value) ->
        require(value.isFinite() && value in handle.min..handle.max) { "'${handle.name}' outside its bounds" }
        val id = minimize(handle).realCoefficients.indexOfFirst { it != 0.0 }
        require(id >= 0) { "'${handle.name}' has no real coordinate" }
        Linear(intArrayOf(), doubleArrayOf(), intArrayOf(id), doubleArrayOf(1.0), LinearOp.EQ, value)
    }
    return if (rows.isEmpty()) {
        problem
    } else {
        problem.withFactors(
            problem.factors.toList() + rows,
            problem.impliedFactorMask?.copyOf(problem.factors.size + rows.size),
        )
    }
}
