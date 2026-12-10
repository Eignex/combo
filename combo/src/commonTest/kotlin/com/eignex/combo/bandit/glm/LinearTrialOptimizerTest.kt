package com.eignex.combo.bandit.glm

import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSpaceDef
import com.eignex.combo.decisions.compileSpace
import com.eignex.combo.decisions.context
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.LinearFeatureProjection
import com.eignex.klause.arithmetic.json.ExactRealJson
import com.eignex.klause.arithmetic.real.compareExactly
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.formats.json.ProblemJson
import com.eignex.klause.ir.SourceRealId
import com.eignex.klause.model.BoolSpec
import com.eignex.klause.model.IntSpec
import com.eignex.klause.propagation.bake
import com.eignex.klause.solver.exactRealValue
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
        val session = BacktrackSolver(space.compiled.problem.bake()).session()
        return LinearTrialOptimizer(
            projection,
            LinearLearning(BayesianRegression(projection.featureSize), MultivariateGaussian),
            HybridDescentSession.klause(space),
            { objective, pins -> session.minimize(objective, BacktrackParams(assumptions = pins)).assignment },
            seed = 3,
            rewards = rewards,
        )
    }

    private fun LinearTrialOptimizer.run(rounds: Int) = repeat(rounds) {
        val trial = suggest(1, context { set(load, 1 + it % 8) }).single()
        complete(trial.id, trial.sample.ints.sum() + 0.25 * it)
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
    fun `restored optimizer continues with the original posterior and recommendations`() {
        val original = optimizer(space, SumStat())
        val restored = optimizer(space, SumStat())
        original.run(6)
        val pending = original.suggest(1, context { set(load, 5) }).single()
        restored.restoreState(throughJson(original.exportState()))

        original.complete(pending.id, 4.0)
        restored.complete(pending.id, 4.0)
        assertEquals(original.exportState(), restored.exportState())
        for (value in 1..8) {
            val given = context { set(load, value) }
            val recommended = original.recommend(given)
            assertEquals(recommended, restored.recommend(given))
            assertEquals(original.predict(recommended, given), restored.predict(recommended, given), 1e-9)
        }
        assertEquals(7L, restored.observationCount)
    }

    @Test
    fun `pending trials complete after a restore and new trial ids continue past them`() {
        val original = optimizer(space)
        original.run(2)
        val pending = original.suggest(1, context { set(load, 2) }).single()
        val restored = optimizer(space)
        restored.restoreState(original.exportState())

        assertEquals(listOf(pending.id), restored.trials.map { it.id })
        restored.complete(pending.id, 1.0)
        val next = restored.suggest(1, context { set(load, 3) }).single()
        assertTrue(next.id > pending.id)
        assertEquals(3L, restored.observationCount)
    }

    @Test
    fun `only open trials are tracked after many complete cancel and fail cycles`() {
        val optimizer = optimizer(space)
        repeat(20) {
            val (completed, closed) = optimizer.suggest(2, context { set(load, 1 + it % 8) }).trials
            optimizer.complete(completed.id, 1.0)
            if (it % 2 == 0) optimizer.cancel(closed.id) else optimizer.fail(closed.id, "lost")
        }
        val open = optimizer.suggest(1, context { set(load, 3) }).single()

        assertEquals(listOf(open), optimizer.trials)
        assertEquals(42L, optimizer.nextTrialId)
        assertEquals(1, optimizer.exportState().pending.size)
    }

    @Test
    fun `closed trial ids stay distinguishable from never issued ids after a restore`() {
        val original = optimizer(space)
        val closed = original.suggest(1, context { set(load, 2) }).single()
        original.complete(closed.id, 1.0)
        val open = original.suggest(1, context { set(load, 4) }).single()
        val restored = optimizer(space)
        restored.restoreState(original.exportState())

        for (optimizer in listOf(original, restored)) {
            assertTrue(closed.id < optimizer.nextTrialId && optimizer.trials.none { it.id == closed.id })
            assertEquals(listOf(open.id), optimizer.trials.map { it.id })
            assertEquals(open.id + 1, optimizer.nextTrialId)
            assertFailsWith<IllegalArgumentException> { optimizer.complete(closed.id, 2.0) }
        }
    }

    @Test
    fun `state keeps no observation history`() {
        val optimizer = optimizer(space)
        optimizer.run(5)

        val state = optimizer.exportState()
        assertEquals(5L, state.observations)
        assertTrue(state.pending.isEmpty())
    }

    @Test
    fun `mismatched state is rejected without changing the optimizer`() {
        val target = optimizer(space, SumStat())
        target.run(2)
        target.suggest(1, context { set(load, 4) })
        val before = target.exportState()
        val smaller = DecisionSpaceDef(variables = mapOf("workers" to IntSpec(1, 8))).compileSpace()
        val foreign = optimizer(smaller, SumStat()).apply {
            val trial = suggest(1, Context.Empty).single()
            complete(trial.id, 1.0)
        }.exportState()

        for (state in listOf(
            foreign,
            before.copy(rewards = null),
            before.copy(observations = -1L),
            before.copy(nextTrialId = 1L),
        )) {
            assertFailsWith<IllegalArgumentException> { target.validateState(state) }
            assertFailsWith<IllegalArgumentException> { target.restoreState(state) }
            assertEquals(before, target.exportState())
        }
    }

    @Test
    fun `state round-trips through JSON and CBOR`() {
        val optimizer = optimizer(space, SumStat())
        optimizer.run(3)
        optimizer.suggest(1, context { set(load, 6) })
        val state = optimizer.exportState()

        assertEquals(state, throughJson(state))
        assertEquals(state, throughCbor(state))
    }

    @Test
    fun `native proposals rank witnesses under irrational symbolic contexts`() {
        val problem = ProblemJson.default.decodeFromString("""{"bools":1,"reals":[{}]}""")
        val native = CompiledDecisionSpace.fromProblem(problem)
        val projection = LinearFeatureProjection(native)
        val optimizer = LinearTrialOptimizer(
            projection,
            LinearLearning(BayesianRegression(projection.featureSize), MultivariateGaussian),
            HybridDescentSession.klause(native),
            { _, _ -> error("native problems optimize through their source strategy") },
            seed = 42,
        )
        val values = listOf("""{"exp":"1"}""", """{"pi":{}}""").map { ExactRealJson.decodeFromString(it) }
        val givens = values.map { value -> context { set(SourceRealId(0), value) } }

        // The second proposal excludes the pending first one, so both witness rankings run.
        val trials = givens.map { optimizer.suggest(1, it).single() }
        for ((trial, value) in trials.zip(values)) {
            assertEquals(0, trial.sample.sample.exactRealValue(0).compareExactly(value))
        }
        for (trial in trials.reversed()) optimizer.complete(trial.id, 10.0)
        assertEquals(2L, optimizer.observationCount)
        for ((given, value) in givens.zip(values)) {
            assertEquals(0, optimizer.recommend(given).sample.exactRealValue(0).compareExactly(value))
        }
    }
}
