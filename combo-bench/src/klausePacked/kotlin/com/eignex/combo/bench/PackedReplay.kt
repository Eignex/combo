package com.eignex.combo.bench

import com.eignex.klause.solver.Sample
import com.eignex.klause.solver.objective.RealBatchObjective
import com.eignex.util.linalg.DenseMatrix

private class PackedScores(meter: Meter) : Scores(meter), RealBatchObjective {
    override fun evaluateBatch(samples: List<Sample>, scores: DoubleArray) = error("Expected a packed box scan")

    override fun evaluateRealBatch(points: DenseMatrix, scores: DoubleArray) {
        val values = meter.evaluate(points)
        for (i in values.indices) scores[i] = -values[i]
    }
}

internal object PackedReplay {
    @JvmStatic
    fun main(args: Array<String>) = replay(args, ::PackedScores)
}
