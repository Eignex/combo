package com.eignex.combo.search

import com.eignex.combo.decisions.NumericDomain
import com.eignex.klause.localsearch.LocalSearchSolver
import com.eignex.klause.localsearch.LocalSearchState
import com.eignex.klause.localsearch.Move
import com.eignex.klause.localsearch.MoveSink
import com.eignex.klause.localsearch.movesource.ConfiguredSource
import com.eignex.klause.localsearch.movesource.MoveSource
import com.eignex.klause.localsearch.movesource.MoveSourceId
import com.eignex.klause.localsearch.movesource.Phase
import com.eignex.klause.localsearch.movesource.Pool
import com.eignex.klause.localsearch.strategy.Cbls
import com.eignex.klause.propagation.BakedProblem
import com.eignex.klause.solver.Sample

// Keep the scoring, feasible acceptance and schedule axes of CBLS. A short scan lets the
// walk commit improvements even when a full coordinate ladder would consume the budget.
internal fun seededBoxSolver(
    problem: BakedProblem,
    box: List<NumericDomain>,
    seeds: List<Sample>,
    neighbors: Int,
    categories: List<IntArray> = emptyList(),
): LocalSearchSolver {
    val source = ConfiguredSource(SeededBoxMoves(box, seeds, neighbors, categories))
    return LocalSearchSolver(problem, Cbls(feasibleResampleCap = 5).copy(sources = listOf(source)))
}

private class SeededBoxMoves(
    private val box: List<NumericDomain>,
    seeds: List<Sample>,
    private val neighbors: Int,
    private val categories: List<IntArray>,
) : MoveSource {
    override val id = MoveSourceId("seeded-box")
    override val phase = Phase.Feasible
    override val pool = Pool.ScoreOnly

    private val unitBox = box.all { it.min == 0.0 && it.max == 1.0 }
    private val current = DoubleArray(box.size)
    private val peers = seeds.map { seed ->
        // Sample exports a copy. Normalize that copy once for all scans and starts.
        val values = seed.reals
        if (!unitBox) {
            for (j in values.indices) values[j] = unit(j, values[j])
        }
        values
    }

    private fun unit(j: Int, x: Double): Double {
        val domain = box[j]
        return (x - domain.min) / (domain.max - domain.min)
    }

    private fun decode(j: Int, x: Double): Double = when {
        x <= 0.0 -> box[j].min
        x >= 1.0 -> box[j].max
        unitBox -> x
        else -> box[j].fromUnit(x)
    }

    override fun generate(state: LocalSearchState, sink: MoveSink) {
        val rng = state.rng
        // Every move in this scan reads the same assignment.
        for (j in current.indices) {
            val x = state.assignment.realValue(j)
            current[j] = if (unitBox) x else unit(j, x)
        }
        // Probe both faces at the start and every four accepted moves. Probing at every
        // step crowds out interior refinement. Skip any endpoint we're already on.
        var remaining = neighbors
        if (neighbors >= 4 && state.step % 4L == 0L) {
            val j = rng.nextInt(box.size)
            val value = state.assignment.realValue(j)
            if (value != box[j].min) {
                sink.addRealSet(j, box[j].min)
                remaining--
            }
            if (value != box[j].max) {
                sink.addRealSet(j, box[j].max)
                remaining--
            }
        }
        if (categories.isNotEmpty() && neighbors >= 10) {
            // Compare both directions at the same scale before committing a step. Keep
            // a third of the scan for atomic label changes, even on endpoint scans.
            val start = rng.nextInt(box.size)
            val radius = if (state.step % 3L == 2L) 0.06 else 0.23
            val pairs = minOf(box.size, neighbors / 6)
            repeat(pairs) { k ->
                val j = (start + k) % box.size
                sink.addRealSet(j, decode(j, current[j] - radius))
                sink.addRealSet(j, decode(j, current[j] + radius))
            }
            val switches = neighbors / 3
            repeat(switches) { switchLabel(state, sink) }
            repeat(remaining - switches - 2 * pairs) { blend(state, sink, false) }
            return
        }
        repeat(remaining) { index ->
            val slot = if (categories.isEmpty()) index % 2 else (index + 2) % 3
            if (slot == 2) {
                switchLabel(state, sink)
            } else if (slot == 0 && peers.isNotEmpty()) {
                blend(state, sink, index == 0)
            } else {
                val j = rng.nextInt(box.size)
                val radius = if (index % 4 == 1) 0.25 else 0.05
                val next = current[j] + rng.nextDouble(-radius, radius)
                sink.addRealSet(j, decode(j, next))
            }
        }
    }

    private fun blend(state: LocalSearchState, sink: MoveSink, midpoint: Boolean) {
        val peer = peers.random(state.rng)
        val weight = if (midpoint) 0.5 else state.rng.nextDouble()
        fun interpolate(j: Int) = decode(j, current[j] + weight * (peer[j] - current[j]))
        if (box.size == 1) {
            sink.addRealSet(0, interpolate(0))
        } else {
            sink.addCompound(List(box.size) { j -> Move.RealSet(j, interpolate(j)) })
        }
    }

    // Change both indicators in one transition. A single flip violates the one-hot relation.
    private fun switchLabel(state: LocalSearchState, sink: MoveSink) {
        val ids = categories.random(state.rng)
        val active = ids.indexOfFirst { state.assignment.boolValue(it) }
        if (active < 0) return
        val next = (active + 1 + state.rng.nextInt(ids.size - 1)) % ids.size
        sink.addCompound(listOf(Move.BoolFlip(ids[active]), Move.BoolFlip(ids[next])))
    }
}
