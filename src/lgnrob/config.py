"""Constants shared by every model family."""

# Cost of switching a categorical feature to another category: half the cost
# of moving a numeric feature across its whole range (numeric costs are in
# [0, 1]). Used by every verifier and by the shared distance.
CATEGORICAL_SWITCH_COST = 0.5

# Repetitions of every inference-time measurement (the minimum over this many
# full test-set passes, after a warm-up).
N_TIMING_REPS = 20
