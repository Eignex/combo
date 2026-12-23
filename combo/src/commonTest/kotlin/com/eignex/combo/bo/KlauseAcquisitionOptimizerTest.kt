package com.eignex.combo.bo

import com.eignex.combo.bo.model.GaussianProcessConfig
import com.eignex.combo.bo.model.GaussianProcessFitting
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
import com.eignex.klause.model.NominalSpec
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

class KlauseAcquisitionOptimizerTest {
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
    fun `flat mixed space draws checked independent starts with deterministic attempt limits`() {
        val space = DecisionSpaceDef(variables = mapOf(
            "kind" to NominalSpec(listOf("a", "b", "c")), "x" to FloatSpec(-5.0, 5.0),
        )).compileSpace()
        val transform = SearchTransform(space)
        val indicators = space.coordinates.nominalIndicators.getValue("kind")
        val bools = BooleanArray(space.problem.numBoolVars)
        bools[indicators.getValue("a")] = true
        val anchor = Sample(bools, longArrayOf(), doubleArrayOf(0.0), exactReals = listOf(BigFraction.ofDouble(0.0)!!))
        val request = AcquisitionRequest(Context.Empty, listOf(anchor), listOf(anchor))
        val search = KlauseAcquisitionOptimizer(transform, candidateCount = 8, maxAttempts = 2, localSteps = 0)
        val random = Random(77)
        val expected = List(2) {
            val units = DenseVector.of(DoubleArray(transform.featureSize) { random.nextDouble() })
            assertNotNull(transform.sampleUnit(units, DecisionSample(anchor))).sample
        }
        val result = search.maximize(linear, request, Random(77))
        assertEquals(3, result.evaluations)
        assertEquals(WitnessTermination.BudgetExhausted, result.termination)
        assertTrue(assertNotNull(result.sample).sample in expected)
    }

    @Test
    fun `mixed GP uses shared label scales independent of the number of labels`() {
        val space = DecisionSpaceDef(variables = mapOf(
            "kind" to NominalSpec(listOf("a", "b")), "x" to FloatSpec(-5.0, 5.0),
            "shape" to NominalSpec(listOf("round", "square", "flat")),
        )).compileSpace()
        val transform = SearchTransform(space)
        val unbound = GaussianProcessSurrogate()
        val gp = BayesianOptimizer(transform, unbound).surrogate as GaussianProcessSurrogate
        val indicators = space.coordinates.nominalIndicators.values.flatMap { it.values }.toSet()
        assertEquals(5, indicators.size)
        val labels = assertNotNull(gp.fitting.lengthScaleGroups)
        val scales = assertNotNull(gp.config.lengthScales)
        assertEquals(transform.featureSize, labels.size)
        for (i in labels.indices) {
            assertEquals(if (i in indicators) 0 else 1, labels[i])
            assertEquals(if (i in indicators) 3.0 else 1.0, scales[i])
        }
        assertNull(unbound.config.lengthScales)
        assertNull(unbound.fitting.lengthScaleGroups)
        assertTrue(BayesianOptimizer(SearchTransform(box()), unbound).surrogate === unbound)
    }

    @Test
    fun `automatic mixed fitting preserves explicit scales and fitting policy`() {
        val transform = SearchTransform(DecisionSpaceDef(variables = mapOf(
            "kind" to NominalSpec(listOf("a", "b")), "x" to FloatSpec(-5.0, 5.0),
        )).compileSpace())
        val config = GaussianProcessConfig(lengthScale = 0.25, noiseVariance = 0.2, hyperparameterTrials = 0)
        fun resolve(gp: GaussianProcessSurrogate) =
            BayesianOptimizer(transform, gp).surrogate as GaussianProcessSurrogate
        val scalar = resolve(GaussianProcessSurrogate(config))
        assertEquals(config, scalar.config)
        assertEquals(listOf(0, 0, 1), scalar.fitting.lengthScaleGroups)
        val custom = GaussianProcessFitting(lengthScaleGroups = listOf(1, 2, 3))
        val scales = config.copy(lengthScales = listOf(0.1, 0.2, 0.3))
        val gp = resolve(GaussianProcessSurrogate(custom, scales))
        assertEquals(scales, gp.config)
        assertEquals(custom, gp.fitting)
    }

    @Test
    fun `a mixed walk can change labels atomically and refine an excluded guide in place`() {
        val space = DecisionSpaceDef(variables = mapOf(
            "kind" to NominalSpec(listOf("a", "b")), "x" to FloatSpec(-5.0, 5.0),
        )).compileSpace()
        val transform = SearchTransform(space)
        val ids = space.coordinates.nominalIndicators.getValue("kind")
        val a = ids.getValue("a")
        val b = ids.getValue("b")
        val bools = BooleanArray(space.problem.numBoolVars) { it == a }
        val anchor = Sample(bools, longArrayOf(), doubleArrayOf(0.0), exactReals = listOf(BigFraction.ZERO))
        val request = AcquisitionRequest(Context.Empty, listOf(anchor), listOf(anchor))
        val search = KlauseAcquisitionOptimizer(
            transform, maxAttempts = 0, starts = 1, evaluations = 48,
        )
        val seen = mutableSetOf<Pair<Double, Double>>()
        val result = search.maximize(
            PointwiseAcquisition { x ->
                DenseVector.of(DoubleArray(x.rows) { i ->
                    assertEquals(1.0, x[i, a] + x[i, b])
                    val real = x[i, x.cols - 1]
                    seen += x[i, b] to real
                    x[i, b] - kotlin.math.abs(real - 0.5)
                })
            },
            request,
            Random(13),
        )
        assertTrue(seen.containsAll(listOf(0.0 to 0.0, 0.0 to 1.0, 1.0 to 0.5)))
        val point = assertNotNull(result.sample).sample
        assertTrue(point.boolValue(b))
        assertEquals(0.0, point.approximateRealValue(0))
        assertEquals(seen.size, result.evaluations)
        assertTrue(result.evaluations <= 48)
    }

    @Test
    fun `only independent linear schema coordinates support the box source`() {
        val constrained = Equality().compileSpace()
        val native = CompiledDecisionSpace.fromProblem(constrained.problem)
        for (space in listOf(constrained, native, Conditional().compileSpace(), Log().compileSpace(), box(1.0, 1.0))) {
            assertNull(boxDomains(SearchTransform(space)))
        }
        assertNull(boxDomains(object : FeatureEncoder<Vector> by SearchTransform(box()) {}))
        val third = BigFraction.ofDouble(3.0)!!.reciprocal()
        val exact = Sample(booleanArrayOf(), longArrayOf(), doubleArrayOf(third.toDouble()), exactReals = listOf(third))
        assertTrue(!exact.representable(assertNotNull(boxDomains(SearchTransform(box())))))
    }

    @Test
    fun `real context remains pinned throughout Klause probe scoring`() {
        val given = Given()
        val space = given.compileSpace()
        val ctx = context { set(given.load, 0.3) }
        val search = KlauseAcquisitionOptimizer(SearchTransform(space), candidateCount = 4, evaluations = 24)
        val result = search.maximize(
            PointwiseAcquisition { x ->
                repeat(x.rows) { assertEquals(0.3, x[it, 0]) }
                linear.evaluate(x)
            },
            AcquisitionRequest(ctx, emptyList(), emptyList()),
            Random(5),
        )
        assertTrue(space.matches(assertNotNull(result.sample).sample, ctx))
        assertTrue(result.evaluations in 1..24)
    }

    @Test
    fun `first scan offers both exact endpoints from an interior seed`() {
        val projection = SearchTransform(box(-7.0, 5.0))
        val search = KlauseAcquisitionOptimizer(projection, maxAttempts = 0, starts = 1, evaluations = 32)
        val request = AcquisitionRequest(Context.Empty, emptyList(), listOf(point(-1.0)))
        for (direction in listOf(-1.0, 1.0)) {
            val batches = mutableListOf<List<Double>>()
            val result = search.maximize(
                PointwiseAcquisition { x ->
                    batches += List(x.rows) { x[it, 0] }
                    DenseVector.of(DoubleArray(x.rows) { direction * x[it, 0] })
                },
                request,
                Random(7),
            )
            assertEquals(listOf(0.5), batches.first())
            assertTrue(batches[1].containsAll(listOf(0.0, 1.0)))
            assertTrue(batches[1].size <= 12)
            val expected = if (direction < 0) -7.0 else 5.0
            assertEquals(expected, assertNotNull(result.sample).sample.reals.single())
            assertEquals(batches.flatten().distinct().size, result.evaluations)
            assertTrue(result.evaluations <= 32)
        }
    }

    @Test
    fun `eligible history leaves budget for generated starts and endpoint refinement`() {
        // The first eight generated starts are interior, so only refinement can reach 1.0.
        val search = KlauseAcquisitionOptimizer(SearchTransform(box()), candidateCount = 8, evaluations = 448)
        val history = List(500) { point(it / 1000.0) }
        val rows = mutableListOf<Double>()
        val result = search.maximize(
            PointwiseAcquisition { x ->
                repeat(x.rows) { rows.add(x[it, 0]) }
                linear.evaluate(x)
            },
            AcquisitionRequest(Context.Empty, emptyList(), history),
            Random(7),
        )
        assertTrue(Random(7).nextDouble() in rows)
        assertEquals(1.0, assertNotNull(result.sample).sample.reals.single())
        assertEquals(rows.distinct().size, result.evaluations)
        assertTrue(result.evaluations <= 448)
    }

    @Test
    fun `initialization alone reserves a generated start only when enabled`() {
        val projection = SearchTransform(box())
        val request = AcquisitionRequest(Context.Empty, emptyList(), listOf(point(0.0), point(0.1)))
        fun best(attempts: Int): Double {
            val search = KlauseAcquisitionOptimizer(projection, maxAttempts = attempts, localSteps = 0, evaluations = 2)
            val result = search.maximize(linear, request, Random(7))
            assertEquals(2, result.evaluations)
            return assertNotNull(result.sample).sample.reals.single()
        }
        assertEquals(0.1, best(0))
        assertEquals(Random(7).nextDouble(), best(1))
    }

    @Test
    fun `batch packing preserves seeded candidates and exact work at arbitrary bounds`() {
        val transform = SearchTransform(box(-7.3, 4.1))
        fun run(width: Int): Pair<DecisionSample, List<Double>> {
            val rows = mutableListOf<Double>()
            val search = KlauseAcquisitionOptimizer(transform, evaluations = 177, batchSize = width)
            val result = search.maximize(
                PointwiseAcquisition { matrix ->
                    assertTrue(matrix.rows in 1..width)
                    repeat(matrix.rows) { rows.add(matrix[it, 0]) }
                    linear.evaluate(matrix)
                },
                empty,
                Random(3),
            )
            assertEquals(177, result.evaluations)
            assertEquals(177, rows.distinct().size)
            val best = assertNotNull(result.sample)
            assertEquals(rows.max(), transform.encode(best)[0])
            return best to rows
        }
        assertEquals(run(1), run(64))
    }

    @Test
    fun `box memo canonicalizes signed zero and survives writes to the feature batch`() {
        val projection = SearchTransform(box())
        val search = KlauseAcquisitionOptimizer(projection, maxAttempts = 0, localSteps = 0, evaluations = 10)
        val negative = Sample(booleanArrayOf(), longArrayOf(), doubleArrayOf(-0.0))
        val positive = point(0.0)
        val anchors = mutableListOf(negative, positive, point(0.5))
        val request = AcquisitionRequest(Context.Empty, listOf(positive), anchors)
        val rows = mutableListOf<Double>()
        val score = PointwiseAcquisition { batch ->
            val values = DoubleArray(batch.rows) { i ->
                val x = batch[i, 0]
                rows.add(x)
                batch[i, 0] = 1.0
                -x
            }
            DenseVector.of(values)
        }
        val first = search.maximize(score, request, Random(0))
        assertEquals(listOf(0.0, 0.5), rows)
        assertEquals(0.5, assertNotNull(first.sample).sample.approximateRealValue(0))
        anchors[2] = point(0.75)
        val next = search.maximize(score, request, Random(0))
        assertEquals(0.75, assertNotNull(next.sample).sample.approximateRealValue(0))
        assertEquals(2, next.evaluations)
        val accepted = search.maximize(score, AcquisitionRequest(Context.Empty, emptyList(), anchors), Random(0))
        assertEquals(0.0, assertNotNull(accepted.sample).sample.approximateRealValue(0))
    }

    @Test
    fun `tiny box deduplicates decoded values and never returns reserved guides`() {
        val hi = Double.fromBits(1.0.toBits() + 1)
        val projection = SearchTransform(box(1.0, hi))
        val anchors = listOf(point(1.0), point(hi))
        val search = KlauseAcquisitionOptimizer(projection, evaluations = 32)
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
        val search = KlauseAcquisitionOptimizer(SearchTransform(box(1.0, hi)), evaluations = 80)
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
        val search = KlauseAcquisitionOptimizer(projection, evaluations = 96)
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
        assertEquals(9, ((first + second).map { it.sample.sample } + point(0.5)).distinct().size)
        assertEquals(4 * 96, resumed.lastSuggestion!!.acquisitionEvaluations)
    }
}
