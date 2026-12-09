package com.eignex.combo.bo

import com.eignex.combo.decisions.BanditSample
import com.eignex.combo.decisions.CompiledDecisionSpace
import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSpace
import com.eignex.combo.decisions.context
import com.eignex.klause.model.FloatLinearConstraint
import com.eignex.klause.model.IntCmpOp
import com.eignex.klause.schema.and
import com.eignex.klause.schema.not
import com.eignex.kumulant.core.PairedStat
import com.eignex.kumulant.core.SeriesStat
import com.eignex.kumulant.schema.ops.maeLoss
import com.eignex.kumulant.schema.ops.mseLoss
import com.eignex.kumulant.schema.runtime.materialize
import com.eignex.kumulant.schema.statStateModule
import com.eignex.kumulant.stat.summary.SumStat
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.cbor.Cbor
import kotlinx.serialization.json.Json
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

@OptIn(ExperimentalSerializationApi::class)
class BayesianOptimizerStateTest {
    private class Discrete : DecisionSpace() {
        val premium by contextBool()
        val a by boolVar()
        val b by boolVar()
        val level by intVar(0, 4)
        val exclusive by constraint { !(a and b) }
    }

    private class Continuous : DecisionSpace() {
        val load by contextFloat(0.0, 10.0)
        val flag by boolVar()
        val capacity by realVar(0.0, 10.0)
        val enough by constraint {
            FloatLinearConstraint(doubleArrayOf(1.0, -1.0), listOf("capacity", "load"), IntCmpOp.GE, 0.0)
        }
    }

    private class Other : DecisionSpace() {
        val flag by boolVar()
    }

    private val json = Json {
        serializersModule = statStateModule
        allowSpecialFloatingPointValues = true
    }
    private val cbor = Cbor { serializersModule = statStateModule }

    private fun optimizer(
        space: CompiledDecisionSpace,
        rewards: SeriesStat<*>? = null,
        trainScore: PairedStat<*>? = null,
        testScore: PairedStat<*>? = null,
    ) = RandomForestOptimizer(
        SearchTransform(space),
        config = ForestOptimizerConfig(
            candidateCount = 32,
            maxWitnessAttempts = 64,
            localSteps = 2,
            initialRandomObservations = 3,
        ),
        randomSeed = 7,
        rewards = rewards,
        trainScore = trainScore,
        testScore = testScore,
    )

    private fun reward(sample: BanditSample): Double = sample.ints.sum() + sample.bools.count { it } * 0.5 +
        sample.sample.reals.sum()

    private fun BayesianOptimizer.run(rounds: Int, context: Context) = repeat(rounds) {
        val trial = suggest(1, context).single()
        complete(trial.id, reward(trial.sample))
    }

    private fun throughJson(state: BayesianOptimizerState): BayesianOptimizerState = json.decodeFromString(
        BayesianOptimizerState.serializer(),
        json.encodeToString(BayesianOptimizerState.serializer(), state),
    )

    private fun throughCbor(state: BayesianOptimizerState): BayesianOptimizerState = cbor.decodeFromByteArray(
        BayesianOptimizerState.serializer(),
        cbor.encodeToByteArray(BayesianOptimizerState.serializer(), state),
    )

    @Test
    fun `restored optimizer continues with the original predictions recommendations and statistics`() {
        val model = Discrete()
        val space = model.compileSpace()
        val given = context { set(model.premium, true) }
        val original = optimizer(space, SumStat(), maeLoss().materialize(), mseLoss().materialize())
        val restored = optimizer(space, SumStat(), maeLoss().materialize(), mseLoss().materialize())
        original.run(6, given)
        val pending = original.suggest(2, given).trials
        restored.restoreState(throughJson(original.exportState()))

        for (trial in pending) {
            original.complete(trial.id, reward(trial.sample))
            restored.complete(trial.id, reward(trial.sample))
        }
        val extra = original.store.snapshot().observations.first().sample
        original.update(extra, given, 3.0)
        restored.update(extra, given, 3.0)

        assertEquals(original.exportState(), restored.exportState())
        for (row in original.store.snapshot().observations) {
            assertEquals(original.predict(row.sample, row.context), restored.predict(row.sample, row.context), 1e-9)
        }
        assertEquals(
            original.predict(original.recommendOrThrow(given), given),
            restored.predict(restored.recommendOrThrow(given), given),
            1e-9,
        )
    }

    @Test
    fun `pending trials complete after a restore and new trial ids continue past them`() {
        val model = Discrete()
        val space = model.compileSpace()
        val given = context { set(model.premium, false) }
        val original = optimizer(space)
        original.run(3, given)
        val pending = original.suggest(2, given).trials
        val restored = optimizer(space)
        restored.restoreState(original.exportState())

        assertEquals(pending.map { it.id }, restored.pendingTrials.map { it.id })
        assertEquals(pending.map { it.sample }, restored.pendingTrials.map { it.sample })
        restored.complete(pending[0].id, 1.0)
        restored.cancel(pending[1].id)
        val next = restored.suggest(2, given).trials
        assertTrue(next.isNotEmpty() && next.all { it.id > pending.last().id })
        assertEquals(4, restored.store.snapshot().observations.size)
    }

    @Test
    fun `real coordinates and float contexts survive a restore`() {
        val model = Continuous()
        val space = model.compileSpace()
        val original = optimizer(space)
        for (load in listOf(1.0 / 3.0, 2.5, 7.0)) original.run(2, context { set(model.load, load) })
        val pending = original.suggest(1, context { set(model.load, 4.0) }).single()
        val restored = optimizer(space)
        restored.restoreState(throughCbor(original.exportState()))

        original.complete(pending.id, reward(pending.sample))
        restored.complete(pending.id, reward(pending.sample))
        for (row in original.store.snapshot().observations) {
            assertEquals(original.predict(row.sample, row.context), restored.predict(row.sample, row.context), 1e-9)
        }
    }

    @Test
    fun `mismatched state is rejected without changing the optimizer`() {
        val model = Discrete()
        val space = model.compileSpace()
        val given = context { set(model.premium, true) }
        val target = optimizer(space, SumStat())
        target.run(2, given)
        target.suggest(1, given)
        val before = target.exportState()
        val foreign = optimizer(Other().compileSpace(), SumStat()).apply { run(2, Context.Empty) }.exportState()

        for (state in listOf(
            foreign,
            before.copy(rewards = null),
            before.copy(nextTrialId = before.pending.single().id),
            before.copy(observations = before.observations.map { it.copy(weight = 0.0) }),
            before.copy(pending = before.pending + before.pending.single().copy(id = before.nextTrialId - 2)),
        )) {
            assertFailsWith<IllegalArgumentException> { target.validateState(state) }
            assertFailsWith<IllegalArgumentException> { target.restoreState(state) }
            assertEquals(before, target.exportState())
        }
    }

    @Test
    fun `state round-trips through JSON and CBOR`() {
        val model = Discrete()
        val space = model.compileSpace()
        val given = context { set(model.premium, true) }
        val optimizer = optimizer(space, SumStat(), testScore = mseLoss().materialize())
        optimizer.run(3, given)
        optimizer.suggest(1, given)
        val state = optimizer.exportState()

        assertEquals(state, throughJson(state))
        assertEquals(state, throughCbor(state))
    }
}
