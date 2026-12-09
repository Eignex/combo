package com.eignex.combo.decisions

import com.eignex.klause.propagation.Assumptions
import com.eignex.klause.solver.Sample
import com.eignex.util.numbers.BigFraction
import com.eignex.util.numbers.fitsLong
import kotlinx.serialization.Serializable

/**
 * Solver coordinates of one assignment in its own compiled decision space, for persisted optimizer
 * state. Real coordinates are kept as their `Double` approximations, so an exact rational or algebraic
 * value comes back rounded to the nearest `Double`.
 *
 * @property bools Boolean columns, indexed by Boolean variable id.
 * @property ints Integer columns, indexed by integer variable id.
 * @property reals Real columns, indexed by real variable id.
 */
@Serializable
data class SampleState(
    val bools: List<Boolean> = emptyList(),
    val ints: List<Long> = emptyList(),
    val reals: List<Double> = emptyList(),
)

/**
 * Context of one evaluation in its own compiled decision space, for persisted optimizer state.
 * Schema contexts are positional: entry `i` belongs to the space's `i`-th context handle of that
 * kind, and null marks an absent optional context. Native pins are keyed by column id. Exact real
 * pins are kept as `Double` approximations.
 *
 * @property bools Values of [CompiledDecisionSpace.contextBools], in order.
 * @property ints Values of [CompiledDecisionSpace.contextInts], in order.
 * @property floats Values of [CompiledDecisionSpace.contextFloats], in order.
 * @property nativeBools Pinned native Boolean columns.
 * @property nativeInts Pinned native integer columns.
 * @property nativeReals Pinned native real columns.
 */
@Serializable
data class ContextState(
    val bools: List<Boolean?> = emptyList(),
    val ints: List<Int?> = emptyList(),
    val floats: List<Double?> = emptyList(),
    val nativeBools: Map<Int, Boolean> = emptyMap(),
    val nativeInts: Map<Int, Long> = emptyMap(),
    val nativeReals: Map<Int, Double> = emptyMap(),
)

internal fun Sample.toState(): SampleState {
    check(exactInts?.all { it.fitsLong() } != false) { "integer coordinates outside Long cannot be exported" }
    return SampleState(bools.toList(), ints.toList(), reals.toList())
}

// Pinned real context columns take the sample's own approximation, so a restored pair still matches.
internal fun CompiledDecisionSpace.exportContext(context: Context, sample: Sample): ContextState {
    check(context.exactInts.isEmpty()) { "integer context outside Long cannot be exported" }
    val bools = context.bools.mapKeys { it.key.name }
    val ints = context.ints.mapKeys { it.key.name }
    val floats = context.floats.mapKeys { it.key.name }
    val reals = context.nativeReals.keys + context.exactReals.keys + context.exactRealValues.keys
    return ContextState(
        contextBools.map { bools[it.name] },
        contextInts.map { ints[it.name] },
        contextFloats.map { floats[it.name] },
        context.nativeAssumptions.bools,
        context.nativeAssumptions.ints,
        reals.associateWith { sample.approximateRealValue(it) },
    )
}

/**
 * Rebuild the assignment and its context, checking that both fit this space and agree with each
 * other. Throws [IllegalArgumentException] on a mismatch.
 */
internal fun CompiledDecisionSpace.restore(sample: SampleState, context: ContextState): Pair<Sample, Context> {
    require(
        sample.bools.size == problem.numBoolVars && sample.ints.size == problem.numIntVars &&
            sample.reals.size == problem.numRealVars,
    ) { "sample coordinates do not match the decision space" }
    require(sample.reals.all { it.isFinite() }) { "real coordinates must be finite" }
    val bounds = problem.intBounds
    for ((id, value) in sample.ints.withIndex()) {
        require(
            (!bounds.hasLower(id) || value >= bounds.lower(id)) && (!bounds.hasUpper(id) || value <= bounds.upper(id)),
        ) { "integer $id outside its bounds" }
        require(problem.intDomainOrNull(id)?.let { value in it } != false) { "integer $id outside its value set" }
    }
    val restored = Sample(
        sample.bools.toBooleanArray(),
        sample.ints.toLongArray(),
        sample.reals.toDoubleArray(),
        // Exact authority equal to the approximation lets witness verification accept rounded reals.
        exactReals = sample.reals.takeIf { it.isNotEmpty() }?.map { requireNotNull(BigFraction.ofDouble(it)) },
    )
    val given = restore(context)
    require(matches(restored, given)) { "sample does not satisfy its context" }
    return restored to given
}

private fun CompiledDecisionSpace.restore(state: ContextState): Context {
    require(
        state.bools.size == contextBools.size && state.ints.size == contextInts.size &&
            state.floats.size == contextFloats.size,
    ) { "context does not match the decision space" }
    require(contextBools.indices.all { contextBools[it].isOptional || state.bools[it] != null }) {
        "a required Boolean context is missing"
    }
    require(contextInts.indices.all { contextInts[it].isOptional || state.ints[it] != null }) {
        "a required integer context is missing"
    }
    val intsInBounds = contextInts.indices.all { i ->
        state.ints[i]?.let { it in contextInts[i].min..contextInts[i].max } != false
    }
    require(intsInBounds) {
        "an integer context is outside its bounds"
    }
    require(
        contextFloats.indices.all { i ->
            state.floats[i]?.let { it.isFinite() && it in contextFloats[i].min..contextFloats[i].max } == true
        },
    ) { "a float context is missing or outside its bounds" }
    require(state.nativeReals.all { (id, value) -> id in coordinates.realHandles && value.isFinite() }) {
        "unknown or nonfinite real context"
    }
    if (state.bools.all { it == null } && state.ints.all { it == null } && state.floats.isEmpty() &&
        state.nativeBools.isEmpty() && state.nativeInts.isEmpty() && state.nativeReals.isEmpty()
    ) {
        return Context.Empty
    }
    return Context(
        contextBools.indices.mapNotNull { i -> state.bools[i]?.let { contextBools[i] to it } }.toMap(),
        contextInts.indices.mapNotNull { i -> state.ints[i]?.let { contextInts[i] to it } }.toMap(),
        contextFloats.indices.associate { contextFloats[it] to requireNotNull(state.floats[it]) },
        Assumptions(state.nativeBools, state.nativeInts),
        state.nativeReals,
    )
}
