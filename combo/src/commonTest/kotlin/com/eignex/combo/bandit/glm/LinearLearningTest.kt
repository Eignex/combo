package com.eignex.combo.bandit.glm

import com.eignex.combo.decisions.DecisionSpaceDef
import com.eignex.combo.decisions.compileSpace
import com.eignex.combo.decisions.context
import com.eignex.combo.shared.HybridDescentSession
import com.eignex.combo.shared.LinearFeatureProjection
import com.eignex.klause.backtrack.BacktrackParams
import com.eignex.klause.backtrack.BacktrackSolver
import com.eignex.klause.model.IntSpec
import com.eignex.klause.propagation.bake
import com.eignex.kumulant.schema.runtime.materialize
import com.eignex.kumulant.schema.spec.BayesianRegression
import com.eignex.kumulant.stat.regression.glm.MultivariateGaussian
import com.eignex.skema.SchemaJson
import kotlinx.serialization.encodeToString
import kotlin.test.*

class LinearLearningTest {
    @Test
    fun `native model and posterior retain canonical serialization`() {
        val text = """{"regression":{"bayesianRegression":{"featureSize":2}},"posterior":"multivariateGaussian"}"""
        val learning = SchemaJson.decodeFromString<LinearLearning>(text)
        assertEquals(BayesianRegression(2), learning.regression)
        assertEquals(learning, SchemaJson.decodeFromString<LinearLearning>(SchemaJson.encodeToString(learning)))
        assertTrue("bayesianRegression" in SchemaJson.encodeToString(learning))
        assertFailsWith<IllegalArgumentException> {
            SchemaJson.decodeFromString<LinearLearning>(text.replace("multivariateGaussian", "factorisedGaussian"))
        }
    }

    @Test
    fun `feedback trains native regression on the context each sample was proposed for`() {
        val space = DecisionSpaceDef(
            variables = mapOf("workers" to IntSpec(1, 8)),
            context = mapOf("load" to IntSpec(1, 8)),
        ).compileSpace()
        val projection = LinearFeatureProjection(space)
        val spec = BayesianRegression(projection.featureSize)
        val oracle = spec.materialize()
        val search = HybridDescentSession.klause(space)
        BacktrackSolver(space.compiled.problem.bake()).session().use { session ->
            val optimizer = LinearTrialOptimizer(
                projection,
                LinearLearning(spec, MultivariateGaussian),
                search,
                { objective, pins -> session.minimize(objective, BacktrackParams(assumptions = pins)).assignment },
            )
            val handle = space.contextInts.single()
            val firstContext = context { set(handle, 2) }
            val secondContext = context { set(handle, 6) }
            val first = optimizer.propose(1, firstContext).single()
            val second = optimizer.propose(1, secondContext).single()
            optimizer.observe(second, secondContext, 90.0)
            oracle.update(projection.encode(second, secondContext), 90.0)
            optimizer.observe(first, firstContext, 10.0)
            oracle.update(projection.encode(first, firstContext), 10.0)
            assertEquals(2L, optimizer.observationCount)
            for ((sample, given) in listOf(first to firstContext, second to secondContext)) {
                val features = projection.encode(sample, given)
                assertEquals(oracle.read().predict(features), optimizer.predict(sample, given), 1e-10)
            }
        }
    }
}
