package com.eignex.combo.bench

import com.eignex.lab.bench.BenchContext
import com.eignex.lab.bench.BenchRequest
import java.nio.file.Files
import kotlin.io.path.readLines
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class BanditBenchTest {
    @Test
    fun `bandits have their own defaults and reject incompatible comparisons`() {
        val cases = ComboLabSuite.plan(BenchRequest(mapOf("workloads" to "bandit")))
        assertEquals(24, cases.size)
        assertTrue(cases.all { it.parameters["algorithms"] == "linear,online-forest,random" && it.parameters["budget"] == "256" })
        for ((workload, algorithm) in listOf("bandit" to "gp", "drift" to "forest", "quadratic" to "linear",
            "delayed,noisy" to "random", "conditional,drift" to "random", "bandit" to "linear,linear")) {
            assertFailsWith<IllegalArgumentException> {
                ComboLabSuite.plan(BenchRequest(mapOf("workloads" to workload, "algorithms" to algorithm)))
            }
        }
    }

    @Test
    fun `rotating the tuning policies preserves every decision and reward`() {
        val root = Files.createTempDirectory("bandit-repeat")
        try {
            val cases = ComboLabSuite.plan(BenchRequest(mapOf(
                "workloads" to "delayed", "seeds" to "3", "budget" to "24", "repetitions" to "2",
                "algorithms" to BanditBench.algorithms.joinToString(","),
            )))
            val traces = cases.mapIndexed { i, case ->
                val dir = root.resolve("pass$i")
                ComboLabSuite.run(case, BenchContext(dir))
                BanditBench.algorithms.associateWith { dir.resolve("report/$it.csv").readLines() }
            }
            assertEquals(traces.first(), traces.last())
        } finally {
            root.toFile().deleteRecursively()
        }
    }

    @Test
    fun `policies share the environment and measure feasible regret before feedback`() {
        val root = Files.createTempDirectory("bandit-bench")
        try {
            val cases = ComboLabSuite.plan(BenchRequest(mapOf("workloads" to "bandit", "seeds" to "11", "budget" to "20")))
            for (case in cases) {
                val workload = case.parameters.getValue("workload")
                val dir = root.resolve(workload)
                val result = ComboLabSuite.run(case, BenchContext(dir))
                val traces = listOf("linear", "online-forest", "random").map { arm ->
                    val rows = dir.resolve("report/$arm.csv").readLines().drop(1).map { it.split(',').map(String::toDouble) }
                    assertEquals(20, rows.size)
                    var sum = 0.0
                    rows.forEachIndexed { index, row ->
                        val load = row[1].toInt()
                        val workers = row[2].toInt()
                        assertTrue(load in 1..6 && workers in load..8)
                        val bestWorkers = when (workload) {
                            "nonlinear" -> load + 2
                            "drift" -> if ((index < 10) == (load >= 4)) 8 else load
                            else -> if (load >= 4) 8 else load
                        }
                        val gap = if (workload == "nonlinear") {
                            val difference = workers - bestWorkers
                            difference * difference / 36.0
                        } else kotlin.math.abs((bestWorkers - workers) * (load - 3.5) / 17.5)
                        assertEquals(gap, row[7], 1e-12)
                        assertEquals(row[3] + row[4], row[5])
                        sum += gap
                        assertEquals(sum, row[8], 1e-12)
                        val updates = when {
                            arm == "random" -> 0
                            workload == "delayed" -> maxOf(0, index - 8)
                            else -> index
                        }
                        assertEquals(updates.toDouble(), row[9])
                    }
                    assertEquals(sum, result.metrics.single { it.name == "$arm.cumulative-regret" }.value, 1e-12)
                    assertEquals(rows.takeLast(10).sumOf { it[7] },
                        result.metrics.single { it.name == "$arm.second-half-regret" }.value, 1e-12)
                    rows.map { it[1] to it[4] }
                }
                assertEquals(1, traces.distinct().size)
            }
        } finally {
            root.toFile().deleteRecursively()
        }
    }
}
