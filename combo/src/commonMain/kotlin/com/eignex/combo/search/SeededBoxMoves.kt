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

// Keep the scoring, feasible acceptance and schedule axes of CBLS. A short scan lets the
// walk commit improvements even when a full coordinate ladder would consume the budget.
internal fun seededBoxSolver(
    problem: BakedProblem,
    box: List<NumericDomain>,
    seeds: List<DoubleArray>,
    neighbors: Int,
): LocalSearchSolver {
    val source = ConfiguredSource(SeededBoxMoves(box, seeds, neighbors))
    return LocalSearchSolver(problem, Cbls(feasibleResampleCap = 5).copy(sources = listOf(source)))
}

private class SeededBoxMoves(
    private val box: List<NumericDomain>,
    private val seeds: List<DoubleArray>,
    private val neighbors: Int,
) : MoveSource {
    override val id = MoveSourceId("seeded-box")
    override val phase = Phase.Feasible
    override val pool = Pool.ScoreOnly

    override fun generate(state: LocalSearchState, sink: MoveSink) {
        val rng = state.rng
        fun unit(j: Int, x: Double) = (x - box[j].min) / (box[j].max - box[j].min)
        // Probe both faces at the start and every four accepted moves. Probing at every
        // step crowds out interior refinement. Skip any endpoint we're already on.
        var remaining = neighbors
        if (neighbors >= 4 && state.step % 4L == 0L) {
            val j = rng.nextInt(box.size)
            val current = state.assignment.realValue(j)
            if (current != box[j].min) {
                sink.addRealSet(j, box[j].min)
                remaining--
            }
            if (current != box[j].max) {
                sink.addRealSet(j, box[j].max)
                remaining--
            }
        }
        repeat(remaining) { index ->
            if (index % 2 == 0 && seeds.isNotEmpty()) {
                val peer = seeds[rng.nextInt(seeds.size)]
                val weight = if (index == 0) 0.5 else rng.nextDouble()
                sink.addCompound(List(box.size) { j ->
                    val x = unit(j, state.assignment.realValue(j))
                    val next = x + weight * (unit(j, peer[j]) - x)
                    Move.RealSet(j, box[j].fromUnit(next.coerceIn(0.0, 1.0)))
                })
            } else {
                val j = rng.nextInt(box.size)
                val radius = if (index % 4 == 1) 0.25 else 0.05
                val next = unit(j, state.assignment.realValue(j)) + rng.nextDouble(-radius, radius)
                sink.addRealSet(j, box[j].fromUnit(next.coerceIn(0.0, 1.0)))
            }
        }
    }
}
