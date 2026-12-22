package com.eignex.combo.bench

import com.eignex.lab.bench.BenchContext
import com.eignex.lab.bench.BenchRequest
import java.nio.file.Files
import kotlin.io.path.readLines
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class SearchBenchTest {
    private fun plan(vararg options: Pair<String, String>) =
        ComboLabSuite.plan(BenchRequest(mapOf("study" to "search", *options)))

    @Test
    fun `search rows freeze the paired design and reject invalid controls`() {
        val cases = plan("seeds" to "1,2", "dimensions" to "2,8", "repetitions" to "2")
        assertEquals(8, cases.map { it.id }.distinct().size)
        assertTrue(cases.all { it.resources.requiredTags.isEmpty() && it.parameters["arms"] == "general,multistart,population,uniform" })
        assertFailsWith<IllegalArgumentException> { plan("seeds" to "7,07") }
        assertFailsWith<IllegalArgumentException> { plan("arms" to "uniform,uniform") }
        assertFailsWith<IllegalArgumentException> { plan("workloads" to "pilot", "dimensions" to "257") }
        assertFailsWith<IllegalArgumentException> { plan("scores" to "15") }
        assertFailsWith<IllegalArgumentException> { plan("anchors" to "true", "deadline-ms" to "100") }
        assertFailsWith<IllegalArgumentException> { plan("phase" to "loop", "deadline-ms" to "100") }
        val dir = Files.createTempDirectory("invalid-search")
        try {
            assertFailsWith<IllegalArgumentException> {
                ComboLabSuite.run(cases.first().copy(id = "tampered"), BenchContext(dir))
            }
        } finally { dir.toFile().deleteRecursively() }
    }

    @Test
    fun `wide pilot fixes the design across search seeds and supports a closed loop`() {
        val dir = Files.createTempDirectory("wide-pilot")
        try {
            val cases = plan("workloads" to "pilot", "dimensions" to "128", "seeds" to "2,3",
                "arms" to "seeded", "scores" to "75")
            val designs = cases.mapIndexed { i, case ->
                val run = dir.resolve("pilot$i")
                ComboLabSuite.run(case, BenchContext(run))
                run.resolve("report/initial.csv").readLines()
            }
            assertEquals(designs[0], designs[1])
            assertEquals(32, designs[0].size)
            assertTrue(designs[0].all { it.split(';').size == 128 })
            val loop = plan("phase" to "loop", "model" to "pilot-ucb", "arms" to "seeded",
                "scores" to "100", "budget" to "3", "workloads" to "rotated").single()
            val result = ComboLabSuite.run(loop, BenchContext(dir.resolve("loop")))
            assertEquals(300.0, result.metrics.single { it.name == "seeded.evaluations" }.value)
            assertFailsWith<IllegalArgumentException> { plan("model" to "pilot-ucb") }
        } finally { dir.toFile().deleteRecursively() }
    }

    @Test
    fun `pilot reproduces the reference posterior and loop completes partial final batch`() {
        val dir = Files.createTempDirectory("search-bench")
        try {
            val pilot = plan("workloads" to "pilot", "arms" to "multistart", "scores" to "96").single()
            val workerCase = pilot.copy(attributes = mapOf("labInputDigest" to
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"))
            val result = ComboLabSuite.run(workerCase, BenchContext(dir.resolve("first")))
            val probes = dir.resolve("first/report/multistart-probes.txt").readLines()
            assertEquals(0.8688462061490959, probes[2].toDouble(), 1e-8)
            assertEquals(96.0, result.metrics.single { it.name == "multistart.evaluations" }.value)
            val loop = plan("phase" to "loop", "arms" to "multistart,population,seeded", "scores" to "75",
                "batch" to "4", "budget" to "5", "dimensions" to "2", "recommend" to "true").single()
            val first = ComboLabSuite.run(loop, BenchContext(dir.resolve("loop")))
            val second = ComboLabSuite.run(loop, BenchContext(dir.resolve("replay")))
            assertEquals(3, first.metrics.count { it.name.endsWith(".recommend-regret") })
            assertEquals(375.0, first.metrics.single { it.name == "seeded.evaluations" }.value)
            val areas = first.metrics.filter { it.name.endsWith(".area") }
            assertEquals(areas, second.metrics.filter { it.name.endsWith(".area") })
            assertTrue(areas.size == 3 && areas.all { it.value in 0.0..1.0 })
            assertEquals(6, dir.resolve("loop/report/population.csv").readLines().size)
        } finally { dir.toFile().deleteRecursively() }
    }
}
