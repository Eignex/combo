package com.eignex.combo.search

import com.eignex.combo.decisions.NumericDomain
import com.eignex.klause.ir.Problem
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
import com.eignex.klause.propagation.bake

// Keep the scoring, feasible acceptance and schedule axes of CBLS. A short scan lets the
// walk commit improvements even when a full coordinate ladder would consume the budget.
internal fun seededBoxSolver(problem: Problem, box: List<NumericDomain>): LocalSearchSolver {
    val source = ConfiguredSource(SeededBoxMoves(box))
    return LocalSearchSolver(problem.bake(), Cbls().copy(sources = listOf(source)))
}

private class SeededBoxMoves(private val box: List<NumericDomain>) : MoveSource {
    override val id = MoveSourceId("seeded-box")
    override val phase = Phase.Feasible
    override val pool = Pool.ScoreOnly

    override fun generate(state: LocalSearchState, sink: MoveSink) {
        val rng = state.rng
        fun unit(j: Int) = (state.assignment.realValue(j) - box[j].min) / (box[j].max - box[j].min)
        repeat(12) {
            val j = rng.nextInt(box.size)
            val radius = if (it % 2 == 0) 0.25 else 0.05
            val next = (unit(j) + rng.nextDouble(-radius, radius)).coerceIn(0.0, 1.0)
            sink.addRealSet(j, box[j].fromUnit(next))
        }
        repeat(4) { step ->
            val weight = if (step == 0) 0.5 else rng.nextDouble()
            sink.addCompound(List(box.size) { j ->
                val x = unit(j)
                val target = if (step == 0) rng.nextInt(2).toDouble() else rng.nextDouble()
                Move.RealSet(j, box[j].fromUnit((x + weight * (target - x)).coerceIn(0.0, 1.0)))
            })
        }
    }
}
