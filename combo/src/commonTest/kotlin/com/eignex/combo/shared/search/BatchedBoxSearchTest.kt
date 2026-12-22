package com.eignex.combo.shared.search

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class BatchedBoxSearchTest {
    private fun search(seed: Int, score: (Double) -> Double) = BatchedBoxSearch(
        dimensions = 1,
        decode = { _, u -> u },
        encode = { _, x -> x },
        evaluate = { rows -> DoubleArray(rows.size) { score(rows[it][0]) } },
        random = Random(seed),
        budget = 120,
        batchSize = 17,
    )

    @Test
    fun `nonlinear ranks skip excluded guides and rejected candidates`() {
        val visited = mutableListOf<Double>()
        val run = search(5) { x ->
            visited.add(x)
            -(x - 0.3) * (x - 0.3)
        }
        run.search(BatchedBoxSearch.Method.Multistart, 8, sequenceOf(doubleArrayOf(0.3)))
        val checked = mutableListOf<Double>()
        val result = run.select(sequenceOf(doubleArrayOf(0.3))) { source, units ->
            assertTrue(source.contentEquals(units))
            checked.add(source.single())
            if (checked.size > 1) source.single() else null
        }
        val ordered = visited.sortedBy { kotlin.math.abs(it - 0.3) }
        assertEquals(ordered.subList(1, 3), checked)
        assertEquals(ordered[2], result)
        assertEquals(120, visited.distinct().size)
    }

    @Test
    fun `flat scores use seeded ties without changing anchor bits`() {
        val anchor = doubleArrayOf(-0.0)
        fun winner(seed: Int): Double? {
            val run = search(seed) { 0.0 }
            run.search(BatchedBoxSearch.Method.Population, 8, sequenceOf(anchor))
            return run.select(sequenceOf(doubleArrayOf(0.0))) { x, _ -> x.single() }
        }
        val winners = (1..5).map(::winner)
        assertEquals(winners, (1..5).map(::winner))
        assertTrue(winners.distinct().size > 1)
        assertTrue(winners.all { it != null && it > 0.0 })
        assertEquals((-0.0).toBits(), anchor.single().toBits())
        assertFailsWith<IllegalArgumentException> {
            search(1) { Double.NaN }.search(BatchedBoxSearch.Method.Uniform, 8, emptySequence())
        }
    }
}
