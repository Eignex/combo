package com.eignex.combo.search

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.assignment
import com.eignex.combo.decisions.conditionedProblem
import com.eignex.combo.decisions.minimizeNative
import com.eignex.combo.decisions.unframed
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.propagation.Assumptions
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.objective.LinearObjective

/** Route a linear objective through the solver appropriate to the space and its pinned context. */
internal fun CompiledDecisionSpace.minimizeLinear(
    objective: LinearObjective,
    assumptions: Assumptions,
    context: Context,
    innerOptimizer: (LinearObjective, Assumptions) -> Sample?,
    backtrack: BacktrackParams = BacktrackParams(maxDecisions = 100_000),
): Sample? {
    if (coordinates.schema == null) {
        return minimizeNative(
            objective,
            context,
            backtrack.copy(assumptions = assumptions),
        ).assignment
    }
    if (!context.hasRealValues && contextFloats.isEmpty()) return innerOptimizer(objective, assumptions)
    return BacktrackSolver(conditionedProblem(context).bake()).minimize(
        objective,
        backtrack.copy(assumptions = assumptions),
    ).assignment?.unframed()
}
