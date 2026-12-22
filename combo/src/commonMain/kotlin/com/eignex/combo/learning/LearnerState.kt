package com.eignex.combo.learning

/**
 * A model that can combine compatible evidence. Merging retains the receiver's observations.
 * Only merge disjoint evidence once. A second merge may count the same observations twice.
 */
interface MergeableEvidence<D> {
    /** Capture model evidence for a learner with the same configuration and feature layout. */
    fun exportData(): D

    /** Add [data] to this model. Implementations may reject incompatible layouts or overlapping trial IDs. */
    fun mergeData(data: D)
}

/**
 * A learner that can resume from a checkpoint under the same definition.
 * Restoration replaces learned state. Random streams are outside this contract.
 */
interface Checkpointable<S> {
    /** Capture the current state without changing the learner. */
    fun exportState(): S

    /** Reject an incompatible checkpoint before changing any part of the learner. */
    fun validateState(state: S)

    /** Validate [state] and replace the current state, including any tracked reward statistics. */
    fun restoreState(state: S)
}
