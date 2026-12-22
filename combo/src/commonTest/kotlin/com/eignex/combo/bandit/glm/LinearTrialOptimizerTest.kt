package com.eignex.combo.bandit.glm

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample
import com.eignex.combo.decisions.DecisionSpaceDef
import com.eignex.combo.decisions.compileSpace
import com.eignex.combo.decisions.context
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.LinearFeatureProjection
import com.eignex.combo.shared.WitnessSearch
import com.eignex.klause.arithmetic.json.ExactRealJson
import com.eignex.klause.arithmetic.real.compareExactly
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.formats.json.ProblemJson
import com.eignex.klause.ir.SourceRealId
import com.eignex.klause.model.BoolSpec
import com.eignex.klause.model.FloatSpec
import com.eignex.klause.model.IntSpec
import com.eignex.klause.solver.exactRealValue
import com.eignex.klause.util.ExecutionControl
import com.eignex.kumulant.core.SeriesStat
import com.eignex.kumulant.schema.spec.BayesianRegression
import com.eignex.kumulant.schema.statStateModule
import com.eignex.kumulant.stat.regression.glm.MultivariateGaussian
import com.eignex.kumulant.stat.summary.SumStat
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.cbor.Cbor
import kotlinx.serialization.json.Json
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

@OptIn(ExperimentalSerializationApi::class)
class LinearTrialOptimizerTest {
    private val space = DecisionSpaceDef(
        variables = mapOf("workers" to IntSpec(1, 8), "cache" to BoolSpec),
        context = mapOf("load" to IntSpec(1, 8)),
    ).compileSpace()
    private val load = space.contextInts.single()

    private val json = Json {
        serializersModule = statStateModule
        allowSpecialFloatingPointValues = true
    }
    private val cbor = Cbor { serializersModule = statStateModule }

    private fun optimizer(space: CompiledDecisionSpace, rewards: SeriesStat<*>? = null): LinearTrialOptimizer {
        val projection = LinearFeatureProjection(space)
        return StreamingLinearOptimizer.build(
            space,
            HybridDescentSession.klause(space),
            LinearLearning(BayesianRegression(projection.featureSize), MultivariateGaussian),
            seed = 3,
            rewards = rewards,
        )
    }

    private fun LinearTrialOptimizer.run(rounds: Int) = repeat(rounds) {
        val given = context { set(load, 1 + it % 8) }
        val sample = propose(1, given).single()
        observe(sample, given, sample.ints.sum() + 0.25 * it)
    }

    private fun throughJson(state: LinearTrialOptimizerState): LinearTrialOptimizerState = json.decodeFromString(
        LinearTrialOptimizerState.serializer(),
        json.encodeToString(LinearTrialOptimizerState.serializer(), state),
    )

    private fun throughCbor(state: LinearTrialOptimizerState): LinearTrialOptimizerState = cbor.decodeFromByteArray(
        LinearTrialOptimizerState.serializer(),
        cbor.encodeToByteArray(LinearTrialOptimizerState.serializer(), state),
    )

    @Test
    fun `configured solver polls cancellation for ordinary and conditioned objectives`() {
        val real = DecisionSpaceDef(
            variables = mapOf("workers" to IntSpec(1, 8)),
            context = mapOf("load" to FloatSpec(0.0, 1.0)),
        ).compileSpace()
        val native = CompiledDecisionSpace.fromProblem(ProblemJson.default.decodeFromString("""{"bools":2}"""))
        for ((target, given) in listOf(
            space to context { set(load, 3) },
            real to context { set(real.contextFloats.single(), 0.25) },
            native to Context.Empty,
        )) {
            var polls = 0
            val control = ExecutionControl {
                polls++
                false
            }
            val learner = StreamingLinearOptimizer.build(
                target,
                HybridDescentSession.klause(target),
                backtrack = BacktrackParams(maxDecisions = 100, cancellation = control),
            )
            val sample = learner.chooseOrThrow(given)
            assertTrue(target.matches(sample.sample, given))
            assertTrue(polls > 0, "the objective solver must receive the supplied cancellation control")
        }
    }

    @Test
    fun `streaming factory supports delayed feedback across a checkpoint without reserving decisions`() {
        val original = StreamingLinearOptimizer.build(space, seed = 42, maximize = false)
        val given = context { set(load, 3) }
        val first: DecisionSample = original.propose(context = given).single()
        assertTrue(space.matches(first.sample, given))
        original.observe(first, given, 8.0)
        val next = original.propose(context = given).single()
        val checkpoint: StreamingLinearOptimizerState = original.exportState()
        val restored = StreamingLinearOptimizer.build(space, seed = 7, maximize = false)
        restored.restoreState(throughJson(checkpoint))
        restored.observe(next, given, 4.0)
        original.observe(next, given, 4.0)
        assertEquals(2L, restored.observationCount)
        assertEquals(original.exportState(), restored.exportState())
        assertEquals(original.recommend(given), restored.recommend(given))
    }

    @Test
    fun `restored optimizer continues with the original posterior and recommendations`() {
        val original = optimizer(space, SumStat())
        val restored = optimizer(space, SumStat())
        original.run(6)
        val given = context { set(load, 5) }
        val proposed = original.propose(1, given).single()
        restored.restoreState(throughJson(original.exportState()))

        original.observe(proposed, given, 4.0)
        restored.observe(proposed, given, 4.0)
        assertEquals(original.exportState(), restored.exportState())
        for (value in 1..8) {
            val context = context { set(load, value) }
            val recommended = original.recommend(context)
            assertEquals(recommended, restored.recommend(context))
            assertEquals(original.predict(recommended, context), restored.predict(recommended, context), 1e-9)
        }
        assertEquals(7L, restored.observationCount)
    }

    @Test
    fun `proposals in one call are distinct`() {
        val optimizer = optimizer(space)
        optimizer.run(3)

        val samples = optimizer.propose(4, context { set(load, 3) })
        assertEquals(4, samples.size)
        assertEquals(4, samples.map { it.ints.toList() to it.bools.toList() }.toSet().size)
    }

    @Test
    fun `proposing leaves the state unchanged`() {
        val optimizer = optimizer(space, SumStat())
        optimizer.run(4)
        val before = optimizer.exportState()

        optimizer.propose(3, context { set(load, 2) })
        assertEquals(before, optimizer.exportState())
        assertEquals(4L, before.observations)
    }

    @Test
    fun `observations need a finite reward and a positive finite weight`() {
        val optimizer = optimizer(space)
        val given = context { set(load, 1) }
        val sample = optimizer.propose(1, given).single()
        for ((reward, weight) in listOf(Double.NaN to 1.0, 1.0 to 0.0, 1.0 to Double.POSITIVE_INFINITY)) {
            assertFailsWith<IllegalArgumentException> { optimizer.observe(sample, given, reward, weight) }
        }
        assertEquals(0L, optimizer.observationCount)
    }

    @Test
    fun `mismatched state is rejected without changing the optimizer`() {
        val target = optimizer(space, SumStat())
        target.run(2)
        val before = target.exportState()
        val smaller = DecisionSpaceDef(variables = mapOf("workers" to IntSpec(1, 8))).compileSpace()
        val foreign = optimizer(smaller, SumStat()).apply {
            observe(propose(1).single(), Context.Empty, 1.0)
        }.exportState()

        for (state in listOf(foreign, before.copy(rewards = null), before.copy(observations = -1L))) {
            assertFailsWith<IllegalArgumentException> { target.validateState(state) }
            assertFailsWith<IllegalArgumentException> { target.restoreState(state) }
            assertEquals(before, target.exportState())
        }
    }

    @Test
    fun `state round-trips through JSON and CBOR`() {
        val optimizer = optimizer(space, SumStat())
        optimizer.run(3)
        val state = optimizer.exportState()

        assertEquals(state, throughJson(state))
        assertEquals(state, throughCbor(state))
    }

    @Test
    fun `native proposals rank witnesses under irrational symbolic contexts`() {
        val problem = ProblemJson.default.decodeFromString("""{"bools":1,"reals":[{}]}""")
        val native = CompiledDecisionSpace.fromProblem(problem)
        val projection = LinearFeatureProjection(native)
        val search = HybridDescentSession.klause(native, candidateBatchSize = 1)
        val optimizer = StreamingLinearOptimizer.build(
            native,
            WitnessSearch { request, random ->
                // The pinned real leaves only two Boolean assignments, including any excluded proposal.
                search.witnesses(request.copy(count = 2 - request.exclude.size), random)
            },
            LinearLearning(BayesianRegression(projection.featureSize), MultivariateGaussian),
            seed = 42,
        )
        val values = listOf("""{"exp":"1"}""", """{"pi":{}}""").map { ExactRealJson.decodeFromString(it) }
        val givens = values.map { value -> context { set(SourceRealId(0), value) } }

        // The second sample of each call excludes the first, so both witness rankings run.
        for ((given, value) in givens.zip(values)) {
            val samples = optimizer.propose(2, given)
            assertEquals(2, samples.size)
            for (sample in samples) {
                assertEquals(0, sample.sample.exactRealValue(0).compareExactly(value))
            }
            optimizer.observe(samples.first(), given, 10.0)
        }
        assertEquals(2L, optimizer.observationCount)
        for ((given, value) in givens.zip(values)) {
            assertEquals(0, optimizer.recommend(given).sample.exactRealValue(0).compareExactly(value))
        }
    }
}
