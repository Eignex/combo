package com.eignex.combo.bo

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.DecisionSpace
import com.eignex.combo.decisions.DecisionSpaceDef
import com.eignex.combo.decisions.FeatureEncoder
import com.eignex.combo.decisions.Scale
import com.eignex.combo.decisions.compileSpace
import com.eignex.combo.decisions.context
import com.eignex.combo.shared.WitnessTermination
import com.eignex.klause.model.FloatSpec
import com.eignex.klause.schema.eq
import com.eignex.klause.schema.plus
import com.eignex.klause.solver.Sample
import com.eignex.util.linalg.DenseVector
import com.eignex.util.linalg.Vector
import com.eignex.util.numbers.BigFraction
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class BoxAcquisitionOptimizerTest {
    private val empty = AcquisitionRequest(Context.Empty, emptyList(), emptyList())
    private val linear = PointwiseAcquisition { x -> DenseVector.of(DoubleArray(x.rows) { x[it, 0] }) }
    private fun box(lo: Double = 0.0, hi: Double = 1.0) =
        DecisionSpaceDef(variables = mapOf("x" to FloatSpec(lo, hi))).compileSpace()

    private fun point(x: Double) = Sample(
        booleanArrayOf(),
        longArrayOf(),
        doubleArrayOf(x),
        exactReals = listOf(BigFraction.ofDouble(x)!!),
    )

    private class Equality : DecisionSpace() {
        val x by floatVar(0.0, 1.0)
        val y by floatVar(0.0, 1.0)
        val sum by constraint { (x + y) eq 1.0 }
    }

    private class Conditional : DecisionSpace() {
        val child by optionalDecisionSpace(::Child)
    }

    private class Child : com.eignex.combo.decisions.SubSpace() {
        val x by floatVar(0.0, 1.0)
    }

    private class Log : DecisionSpace() {
        val x by floatVar(1.0, 10.0, Scale.Log)
    }

    private class Given : DecisionSpace() {
        val load by contextReal(0.0, 1.0)
        val x by floatVar(0.0, 1.0)
    }

    @Test
    fun `unsupported requests delegate unchanged before random draws`() {
        val constrained = Equality().compileSpace()
        val native = CompiledDecisionSpace.fromProblem(constrained.problem)
        val given = Given()
        fun verify(space: CompiledDecisionSpace, request: AcquisitionRequest, acquisition: Acquisition) {
            val sentinel = CandidateSelection(null, WitnessTermination.BudgetExhausted, 33)
            val search = BoxAcquisitionOptimizer(
                SearchTransform(space),
                fallback = AcquisitionOptimizer { a, q, r ->
                    assertTrue(a === acquisition && q === request)
                    assertEquals(Random(5).nextLong(), r.nextLong())
                    sentinel
                },
            )
            assertTrue(search.maximize(acquisition, request, Random(5)) === sentinel)
            assertNotNull(search.lastFallbackReason)
            assertEquals(0, search.lastAttempts)
        }
        for (space in listOf(constrained, native, Conditional().compileSpace(), Log().compileSpace(), box(1.0, 1.0))) {
            verify(space, empty, linear)
        }
        val request = AcquisitionRequest(context { set(given.load, 0.3) }, emptyList(), emptyList())
        verify(given.compileSpace(), request, linear)
        verify(box(), request, linear)
        verify(box(), empty, Acquisition { error("unknown acquisition must not be evaluated") })
        val third = BigFraction.ofDouble(3.0)!!.reciprocal()
        val exact = Sample(booleanArrayOf(), longArrayOf(), doubleArrayOf(third.toDouble()), exactReals = listOf(third))
        verify(box(), AcquisitionRequest(Context.Empty, listOf(exact), emptyList()), linear)
    }

    @Test
    fun `custom projection retains its supplied general optimizer`() {
        val projection = object : FeatureEncoder<Vector> by SearchTransform(box()) {}
        val sentinel = CandidateSelection(null, WitnessTermination.BudgetExhausted, 33)
        val search = BoxAcquisitionOptimizer(projection, fallback = AcquisitionOptimizer { _, _, _ -> sentinel })
        assertTrue(search.maximize(linear, empty, Random(5)) === sentinel)
        assertNotNull(search.lastFallbackReason)
    }

    @Test
    fun `batch packing preserves seeded candidates and exact work at arbitrary bounds`() {
        val transform = SearchTransform(box(-7.3, 4.1))
        for (strategy in BoxSearchStrategy.entries) {
            fun run(width: Int): Pair<DecisionSample, List<Double>> {
                val rows = mutableListOf<Double>()
                val search = BoxAcquisitionOptimizer(transform, strategy, 177, width)
                val result = search.maximize(
                    PointwiseAcquisition { matrix ->
                        assertTrue(matrix.rows in 1..width)
                        repeat(matrix.rows) { rows.add(matrix[it, 0]) }
                        linear.evaluate(matrix)
                    },
                    empty,
                    Random(3),
                )
                assertNull(search.lastFallbackReason)
                assertEquals(177, result.evaluations)
                assertEquals(177, rows.distinct().size)
                val best = assertNotNull(result.sample)
                assertEquals(rows.max(), transform.encode(best)[0])
                return best to rows
            }
            assertEquals(run(1), run(64))
        }
    }

    @Test
    fun `tiny box deduplicates decoded values and never returns reserved guides`() {
        val hi = Double.fromBits(1.0.toBits() + 1)
        val projection = SearchTransform(box(1.0, hi))
        val anchors = listOf(point(1.0), point(hi))
        val search = BoxAcquisitionOptimizer(projection, evaluations = 32)
        for (excluded in listOf(anchors.takeLast(1), anchors)) {
            val request = AcquisitionRequest(Context.Empty, excluded, anchors)
            val result = search.maximize(linear, request, Random(4))
            assertEquals(2, result.evaluations)
            if (excluded.size == 2) {
                assertNull(result.sample)
                assertEquals(WitnessTermination.BudgetExhausted, result.termination)
            } else {
                assertEquals(1.0, result.sample!!.sample.reals.single())
            }
        }
        assertFailsWith<IllegalArgumentException> {
            search.maximize(PointwiseAcquisition { DenseVector.zero(0) }, empty, Random(5))
        }
    }

    @Test
    fun `seeded walk respects exclusions even on a box with two representable points`() {
        val hi = Double.fromBits(1.0.toBits() + 1)
        val search = BoxAcquisitionOptimizer(SearchTransform(box(1.0, hi)), BoxSearchStrategy.Seeded, evaluations = 80)
        val anchors = listOf(point(1.0), point(hi))
        val partial = search.maximize(linear, AcquisitionRequest(Context.Empty, listOf(point(hi)), anchors), Random(7))
        assertEquals(1.0, assertNotNull(partial.sample).sample.reals.single())
        val full = search.maximize(linear, AcquisitionRequest(Context.Empty, anchors, anchors), Random(7))
        assertNull(full.sample)
        assertEquals(2, full.evaluations)
        assertEquals(WitnessTermination.BudgetExhausted, full.termination)
    }

    @Test
    fun `pending reservations survive restore and deterministic completions remain excluded`() {
        val projection = SearchTransform(box())
        val search = BoxAcquisitionOptimizer(projection, evaluations = 96)
        fun optimizer() = BayesianOptimizer(
            projection,
            GaussianProcessSurrogate(),
            acquisitionOptimizer = search,
            initialDesign = RandomInitialDesign(1, 0.0),
        )
        val original = optimizer()
        original.train(DecisionSample(point(0.5)), 1.0, 1.0)
        val first = original.suggest(4)
        val resumed = optimizer()
        resumed.restoreState(original.exportState())
        val second = resumed.suggest(4)
        assertNull(search.lastFallbackReason)
        assertEquals(9, ((first + second).map { it.sample.sample } + point(0.5)).distinct().size)
        assertEquals(4 * 96, resumed.lastSuggestion!!.acquisitionEvaluations)
    }
}
