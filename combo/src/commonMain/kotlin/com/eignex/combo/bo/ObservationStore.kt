package com.eignex.combo.bo

import com.eignex.combo.decisions.Context
import com.eignex.combo.decisions.DecisionSample

/**
 * One evaluated configuration, preserving context and its statistical weight.
 *
 * @property sample Evaluated solver assignment.
 * @property context Context supplied when evaluating the assignment.
 * @property reward Finite observed response.
 * @property weight Positive finite observation weight.
 * @property noiseVariance Optional known observation variance in squared reward units.
 */
data class Observation(
    val sample: DecisionSample,
    val context: Context,
    val reward: Double,
    val weight: Double = 1.0,
    val noiseVariance: Double? = null,
) {
    init {
        require(noiseVariance == null || (noiseVariance >= 0.0 && noiseVariance.isFinite()))
        require(reward.isFinite()) { "reward must be finite" }
        require(weight > 0.0 && weight.isFinite()) { "observation weight must be positive and finite" }
    }
}

/**
 * Consistent snapshot of an observation store, in insertion order.
 *
 * @property revision Store revision at capture time.
 * @property observations Observations independent of later store appends.
 */
data class ObservationHistory(val revision: Long, val observations: List<Observation>)

/**
 * Append-only observation history for one decision-space schema. Implementations may
 * keep observations in memory or persist them externally. A successful append advances
 * [revision]; [snapshot] captures that revision and its observations consistently.
 */
interface ObservationStore {
    /** Monotonically increasing revision used to invalidate fitted models. */
    val revision: Long

    /**
     * Atomically append one observation and advance the revision. A failed append must
     * leave both history and revision unchanged. Earlier evaluations remain intact.
     */
    fun append(observation: Observation)

    /** Capture a stable history; subsequent appends must not modify the returned rows. */
    fun snapshot(): ObservationHistory

    /**
     * Atomically replace the whole history with [observations], in order. Unless both the old and
     * new history are empty, [revision] moves past every earlier value. A failed restore must leave
     * both history and revision unchanged.
     */
    fun restore(observations: List<Observation>)
}

/** Single-threaded in-memory store retaining the entire observation history. */
class InMemoryObservationStore : ObservationStore {
    private val observations = mutableListOf<Observation>()

    override var revision: Long = 0L
        private set

    override fun append(observation: Observation) {
        observations += observation
        revision++
    }

    override fun snapshot(): ObservationHistory = ObservationHistory(revision, observations.toList())

    override fun restore(observations: List<Observation>) {
        if (observations.isEmpty() && this.observations.isEmpty()) return
        val rows = observations.toList()
        this.observations.clear()
        this.observations += rows
        revision = maxOf(revision + 1, rows.size.toLong())
    }
}
