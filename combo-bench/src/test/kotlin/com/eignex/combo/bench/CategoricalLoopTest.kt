package com.eignex.combo.bench

import java.io.PrintWriter
import java.io.StringWriter
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class CategoricalLoopTest {
    @Test
    fun `mixed comparison selects distinct reproducible recipes within one build`() {
        fun points(baseline: Boolean): List<List<String>> {
            val input = "4 3 9401 4 2\n3.0\n2.0\n1.0\n0.0\n"
            val output = StringWriter()
            CategoricalLoop.run(input.reader().buffered(), PrintWriter(output, true), baseline)
            return output.toString().trim().lines().dropLast(1).map { it.split(' ').drop(2) }
        }
        val baseline = points(true)
        val mixed = points(false)
        assertEquals(3, mixed.distinct().size)
        assertTrue(baseline != mixed)
        assertEquals(baseline, points(true))
        assertEquals(mixed, points(false))
    }

    @Test
    fun `each study starts at the shared center and emits legal distinct suggestions`() {
        val choices = listOf(2, 5, 2)
        val input = choices.joinToString("") { "8 $it 9301 4 8\n3.0\n2.0\n1.0\n0.0\n" }
        val output = StringWriter()
        CategoricalLoop.run(input.reader().buffered(), PrintWriter(output, true))
        val studies = output.toString().trim().lines().chunked(4)
        assertEquals(choices.size, studies.size)
        val samples = studies.mapIndexed { index, lines ->
            assertEquals("done", lines.last())
            val points = lines.dropLast(1).map { line ->
                val fields = line.split(' ')
                assertTrue(fields[0].toLong() > 0)
                assertTrue(fields[1].toInt() in 1..448)
                fields.drop(2).map(String::toInt).also { x ->
                    assertEquals(8, x.size)
                    assertTrue(x.all { it in 0 until choices[index] })
                    assertTrue(x.any { it != 0 })
                }
            }
            assertEquals(3, points.distinct().size)
            points
        }
        assertEquals(samples.first(), samples.last())
    }
}
