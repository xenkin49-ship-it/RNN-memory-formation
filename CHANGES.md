# Log of choices and changes

## Choices made where the plan left room (before the main run)

| Topic | Choice | Why |
|---|---|---|
| Accuracy | A trial is correct if the mean output over the 3-step response window has the sign of the cue. Chance is 0.5. | Simple, one rule for all groups. |
| Stop rule | Accuracy is checked every 25 updates on 256 trials per delay. EVERY criterion delay must reach 99%. The 500 extra updates follow even if the criterion came late. | The plan fixes the threshold, not how it is checked. |
| Delays in a batch | Every trial draws its own delay. Short trials are padded and the padding has zero loss weight. | True trial-by-trial randomness. |
| Noise | Added inside the tanh. | It then acts like noisy input. |
| Bias | Learned, starts at 0. | Standard RNN. Without a bias, the two cues would be forced to be mirror images. |
| Input and readout weights | N(0, 1/2) and N(0, 1/64). | Not in the plan. |
| Random streams | Seed + group + purpose. The same seed in two groups gives different initial weights. | Mann-Whitney assumes independent samples. |
| Delay step d | The update from the state after d-1 delay steps to the state after d. Steps 10 to 12 use only states inside a 12-step delay. | "Steps 10 to 12" had two possible readings. |
| Failed networks | Primary test on networks that learned; the same test on all networks is also reported. | Nothing dropped silently. |
| Cues with different long-run classes | The network is called "unclear"; both classes are kept in the table. | Rule needed before the run. |

## Changes made while testing the code (before the main run)

1. **Random starts for the fixed-point search.** A test on a 64-unit network with known
   answers failed: raw random starts found the saddle but neither stable point. Each random
   start is now also used after 100 free steps. No trained network was involved.
2. **Training-length check added.** Three throwaway networks (seed 900) reached the 99%
   criterion at the first check, after 25 updates. The planned stop rule was kept. A
   comparison with 5500 instead of 500 extra updates was added to the robustness sweep.

Seeds used only for debugging: 900, 901, 950, 951. They are in no result.

## Changes after the first complete main run

None of these changed training or the primary measure. After changes 1 and 2, every column
of the first run's `networks.csv` was compared with the new one: identical.

1. **More checkpoints.** Every update up to 50 is now saved (before: every 10). In the random
   group two stable points had often appeared by update 10, the first checkpoint after 0.
2. **Untrained baseline added (post hoc).** The primary measure and the long-run class are also
   taken before training, to see whether movement is learned or inherited.
3. **"Lost again" column added to the sweep (post hoc).** Some networks reached the criterion
   and then fell below 99% during the extra updates. They still count as learned, because the
   rule was set before the run, but they are now listed.
4. **Orbit comparison (post hoc, exploratory).** The distance between the long-run orbits of the
   two cues was planned as a column; relating it to accuracy was not.
5. **Two checks added for the report (post hoc).** The share of unseen delays at which a fixed-delay
   network is almost always right or wrong, and the base rate of eigenvalues near +1 at ordinary
   saddles.
