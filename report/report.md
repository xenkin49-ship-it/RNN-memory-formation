# Bowl or clock? Delay predictability and the dynamics of working memory in RNNs

*A replication with a small extension of Orhan & Ma (2019).*

## 1. Question

To act on a cue that is gone, a network must hold it in its own activity. It can do this in two
ways. It can settle into a **stable state** for each memory, like a ball at the bottom of a
bowl. Or its activity can **keep moving** along a path that differs between memories, like the
hands of a clock. A clock works if you know when you will read it. If the moment is unknown, a
state that does not change is safer.

**Hypothesis, written before the main run:** random delay gives stable states, fixed delay
gives moving activity.

## 2. Background

Orhan & Ma (2019) trained RNNs on several short-term memory tasks. Persistent and sequential
activity appeared as two ends of one spectrum. Variable delays moved networks towards
persistent activity, and stronger initial coupling moved them towards sequences. This project repeats
the delay comparison in a smaller tanh network and adds a dynamical systems analysis of the
mechanism. Their networks differed from ours: 500 rectified linear units, with variable delays
drawn from four values.

Related work gives reasons for caution. Ghazizadeh & Ching (2021) found several distinct
mechanisms in RNNs trained on one memory task, including slow manifolds that forget over time.
In mice, Park et al. (2019) found that prefrontal activity depended on whether the delay was
predictable, but it kept changing over time in both conditions. So the RNN result should not
be read as a description of cortex.

## 3. Methods

**Task.** 2 quiet steps, a cue of +1 or -1 for 2 steps, a delay, a one-step go signal, and a
3-step response window that starts at the go step. The target is 0 before go and the cue value
in the window (Fig. 1). A trial is correct if the mean output in the window has the sign of
the cue. Chance is 0.5.

**Groups.** *Random*: delay uniform on 5 to 20. *Fixed 20*: always 20. *Fixed 12*: always 12,
which controls for the shorter average delay of the random group (12.5). Each group has
20 networks. One network is one sample.

**Network and training.** h(t+1) = tanh(W h(t) + W_in x(t) + b + noise), 64 units, linear
readout, noise SD 0.05, W drawn from N(0, g²/64) with g = 1.0. Adam, learning rate 1e-3, batch
64, gradient clipping at 1.0, mean squared error with the response window weighted 5 times.
Training stops exactly 500 updates after accuracy reaches 99% on every training delay checked
(5, 10, 15 and 20 for random), with at most 6000 updates to get there.

**Primary measure.** The mean Euclidean norm of h(t+1) - h(t) at delay steps 10 to 12, noise
off, averaged over both cues. Near 0 means stable. **Secondary measure.** Mean accuracy over
all delays from 21 to 60, which no group was trained on.

**Dynamical systems analysis.** During the delay the noise-free network is a map
h(t+1) = F(h(t)). Time is discrete, so a fixed point is stable if every eigenvalue of the
Jacobian has |λ| < 1. We minimised ||F(h) - h||² from visited and random states (Sussillo &
Barak, 2013). A point is *fixed* if ||F(h) - h|| < 1e-10, and *slow* if it is a local minimum
with a speed below 0.05. Points closer than 1e-3 were merged. Long-run behaviour (2000 steps,
the first 1000 discarded) was classed as fixed point, periodic, quasi-periodic, irregular or
unclear by rules set in advance, using the largest Lyapunov exponent λ₁. All code was first tested on
systems with known answers: the one-neuron map h → tanh(wh) and its pitchfork at w = 1
(Fig. S1), the logistic map, and rotations on a circle.

**Statistics.** Two-sided Mann-Whitney tests, random against each fixed group, with Holm
correction. Cliff's delta with a bootstrap 95% interval (10,000 resamples). Everything else is
secondary or descriptive.

![Fig 1](../results/figures/fig1_task.png)

**Figure 1. Task and groups.** (a) One trial. (b) Delays used in training.

## 4. Results

**All networks learned.** 0 of 60 networks failed. Learning was very
fast: every network passed the 99% criterion at the first check (update
25), so all trained for
525 updates.

**Primary result.** Random-delay networks barely moved during the delay: median
0.016 per step (range 0.006
to 0.046). Fixed-delay networks kept moving: median
3.72 for fixed 20 (range
0.66 to 6.83) and
3.38 for fixed 12 (range
2.78 to 4.33; Fig. 2a).
The groups did not overlap: Cliff's delta was 1.00 and
1.00, with Holm-corrected p = 2.9e-11 and
2.9e-11. The bootstrap intervals are
[1.00, 1.00] and
[1.00, 1.00]. Their zero width is an
artefact of complete separation, not proof of certainty. Because fixed 12 behaves like fixed 20,
a shorter average delay does not explain the difference.

**Unseen delays.** Every random-delay network stayed at 1.00
accuracy up to delay 60. The fixed groups were near chance on average: median
0.51 (fixed 20) and
0.53 (fixed 12). They were rarely guessing: at
81% of the unseen delays a network was at least 95% right or at least
95% wrong. Accuracy swung between 0 and 1 as the delay grew (Fig. 2c): the readout is right when the rotating state
happens to be on the correct side, and wrong half a turn later. This is why a single long
delay would be misleading. A few fixed-delay networks did generalise.

![Fig 2](../results/figures/fig2_results.png)

**Figure 2. Primary and secondary measures.** One point or row is one network. Bars are medians.
(a) Movement per step. (b) Mean accuracy on delays 21 to 60. (c) Accuracy at each delay. Blue:
correct. Red: systematically wrong. Black bar: trained delays.

**Mechanism: two bowls or one orbit.** All 20 random-delay
networks had two stable fixed points, one per cue, with at least one saddle between them
(Fig. 3a). The slowest direction at these points had a median time constant of
2.3 steps, so the state settles quickly. Of the
26 saddles, 26 had a real
leading eigenvalue above 1 and 19 had exactly one
unstable direction: a simple ridge between two valleys (Fig. 4a, b).

In the fixed groups, 17 of
20 (fixed 20) and 17 of
20 (fixed 12) networks were quasi-periodic, with λ₁ close to 0. None
was periodic with a period up to 500 steps, and none was irregular. Their saddles mostly had
complex leading eigenvalues outside the unit circle
(26 of 28 and
26 of 32), so nearby states
spiral outwards (Fig. 3b, 4c). Delay activity was close to one-dimensional in the random group
(median participation ratio 1.07) and used more
dimensions in the fixed groups (4.8 and
4.5).

4 fixed-delay networks did end in two stable points, but not by the time that matters:
they still moved by at least 3.3 per step at delay
steps 10 to 12. The primary measure and the long-run class therefore answer different questions.

![Fig 3](../results/figures/fig3_state_space.png)

**Figure 3. State space during the delay.** For each group, the network closest to the group
median of the primary measure (not hand-picked). 60 noise-free steps, projected on the first two
principal components. (a) The arrows show the saddle's unstable direction. (b) This saddle has
several unstable directions, so no single arrow is drawn.

![Fig 4](../results/figures/fig4_eigenvalues.png)

**Figure 4. Eigenvalues and the unit circle.** Grey: inside the circle (shrinking). Coloured:
outside (growing). (c) shows quasi-periodic networks only.

**Basins.** In the random group the memories were hard to knock out. Random pushes as large as
the distance between the two memories were corrected 99.5% of
the time, and 91.4% at twice that distance (Fig. S3). This
flatters the network, because a random direction in 64 dimensions rarely points at the other
memory. Pushed straight towards it, the state stopped returning about half way (median
0.50 of the distance). For moving networks this measure is not
applicable.

**The clock is partly inherited (not planned in advance).** Before training, all groups already
moved: medians 1.49 (random),
1.55 (fixed 20) and
1.47 (fixed 12). Random-delay training cut each network's
movement to a median of 1.2% of its starting value.
Fixed-delay training multiplied it by 2.1 and
2.3 (Fig. S2b). So fixed delay does not build a clock
from nothing. It keeps and strengthens movement that random initial weights provide.

**Emergence.** In the five random-delay networks followed through training, two stable points
appeared within the first 10 updates or were
already there (Fig. 5b). They did not always appear once and stay: in one network they vanished
and came back. New points were born with a real eigenvalue close to +1, as expected for a
saddle-node or pitchfork-type bifurcation
(21 changes in the random group were supported by
eigenvalues, 0 were not; for comparison, only
6% of ordinary saddles in trained networks have an eigenvalue
that close to +1). In the fixed groups, some
central points became unstable through a complex pair crossing |λ| = 1 (Neimark-Sacker type).

![Fig 5](../results/figures/fig5_emergence.png)

**Figure 5. Emergence during training.** Five networks per group. (a) Primary measure. (b) Number
of networks with two stable points. (c) Largest |λ| at the fixed point that starts at zero,
followed until it vanished or jumped. Grey line: the first accuracy check.

**Link to behaviour (descriptive).** Every network with two stable memories had an accuracy above
0.95 on unseen delays. Of 34 quasi-periodic networks,
6 also reached at least 0.9. In all of these, the two cues ran on
**separate orbits** (smallest distance at least 5.3). In the
other 28 it was below 0.5 in
27: both cues shared one orbit, and the memory was only in the
phase (Fig. S5). So what may matter for long delays is not standing still, but
keeping the two memories apart. This was found after seeing the data and needs its own test.

**Robustness.** 126 extra networks, 6 per group in each cell:

| Learning rate | g | Extra updates | Failed (R / F20 / F12) | Lost again (R / F20 / F12) | Median movement (R / F20 / F12) | Delta F20 | Delta F12 | Effect |
|---|---|---|---|---|---|---|---|---|
| 0.0003 | 0.5 | 500 | 0 / 6 / 0 | 0 / 0 / 0 | 0.007 / n/a / 2.212 | n/a | 1.00 | weaker |
| 0.0003 | 1 | 500 | 0 / 0 / 0 | 0 / 0 / 0 | 0.033 / 3.831 / 2.701 | 1.00 | 1.00 | holds |
| 0.001 | 0.5 | 500 | 0 / 3 / 0 | 0 / 0 / 0 | 0.002 / 0.592 / 2.783 | 0.44 | 1.00 | weaker |
| 0.001 | 1 | 500 | 0 / 0 / 0 | 0 / 0 / 0 | 0.016 / 5.231 / 3.202 | 1.00 | 1.00 | holds |
| 0.003 | 0.5 | 500 | 0 / 1 / 0 | 0 / 2 / 1 | 0.002 / 11.287 / 3.174 | 1.00 | 0.67 | weaker |
| 0.003 | 1 | 500 | 0 / 0 / 0 | 0 / 0 / 0 | 0.010 / 6.614 / 3.678 | 1.00 | 1.00 | holds |
| 0.001 | 1 | 5500 | 0 / 0 / 0 | 0 / 0 / 0 | 0.002 / 6.573 / 5.404 | 1.00 | 1.00 | holds |

*R: random, F20: fixed 20, F12: fixed 12. "Failed": never reached 99%. "Lost again": reached it, but
was below 99% after the 500 or 5500 extra updates. Movement and delta use all networks that
reached the criterion. "Holds": delta of at least 0.8 against both fixed groups.*

All 42 random-delay networks ended in stable states, with movement of at most
0.064. With g = 1.0 the effect held at every learning rate and with
5500 instead of 500 extra updates. With g = 0.5 no cell met the preset rule. Weakly coupled networks forget
quickly at the start, and a constant 20-step delay was then hard to learn at all: at learning
rate 3e-4 every fixed-20 network failed, and at 1e-3 half of them did. Two of the three that succeeded
at 1e-3 ended in stable states. Fixed 12 still moved more than random there. At 3e-3 its lower
delta comes from one network that lost the task again and went silent.
That stronger initial coupling favours moving solutions agrees with
Orhan & Ma (2019).

## 5. Limitations

1. **Short training.** The sign-based criterion was met at the first check. The result describes
   networks after 525 updates. The long-training cell gave the
   same pattern, but with 6 networks per group.
2. **Dependence on g.** With g = 1.0 the untrained network already moves. The effect is clear in
   that regime and weaker at g = 0.5.
3. **Two things change together.** The random group has unpredictable delays and also sees *short*
   delays, which are easier to learn. Fixed 12 matches the average delay, not the shortest.
   A variable group without short delays would separate the two.
4. **One task, one bit, one small architecture.** Nothing here shows what happens with richer
   memories, gated units or real neurons.
5. **Fixed-point searches can miss points.** We report what was found from about 600 starts per
   network. "Quasi-periodic" could also be a period longer than 500 steps.
   2 networks stayed "unclear".
6. **The bifurcation evidence is indirect.** An eigenvalue within 0.1 of +1 at the first checkpoint
   after a change is consistent with a bifurcation. It does not prove its type.
7. **The orbit finding is exploratory**, and the behaviour link is a correlation.

## References

1. Orhan, A. E., & Ma, W. J. (2019). A diverse range of factors affect the nature of neural
   representations underlying short-term memory. *Nature Neuroscience*, 22(2), 275-283.
   [doi:10.1038/s41593-018-0314-y](https://doi.org/10.1038/s41593-018-0314-y)
   (correction: [doi:10.1038/s41593-019-0348-9](https://doi.org/10.1038/s41593-019-0348-9)).
   Coupling, network and delay details were read in the preprint,
   [doi:10.1101/244707](https://doi.org/10.1101/244707).
2. Sussillo, D., & Barak, O. (2013). Opening the black box: low-dimensional dynamics in
   high-dimensional recurrent neural networks. *Neural Computation*, 25(3), 626-649.
   [doi:10.1162/NECO_a_00409](https://doi.org/10.1162/NECO_a_00409)
3. Ghazizadeh, E., & Ching, S. (2021). Slow manifolds within network dynamics encode working memory
   efficiently and robustly. *PLoS Computational Biology*, 17(9), e1009366.
   [doi:10.1371/journal.pcbi.1009366](https://doi.org/10.1371/journal.pcbi.1009366)
4. Park, J. C., Bae, J. W., Kim, J., & Jung, M. W. (2019). Dynamically changing neuronal activity
   supporting working memory for predictable and unpredictable durations. *Scientific Reports*, 9,
   15512. [doi:10.1038/s41598-019-52017-8](https://doi.org/10.1038/s41598-019-52017-8)
5. Strogatz, S. H. (2024). *Nonlinear Dynamics and Chaos* (3rd ed.). CRC Press.
   Textbook for fixed points, stability and bifurcations.
6. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
   Statistics*, 6(2), 65-70.
7. Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions.
   *Psychological Bulletin*, 114(3), 494-509.
   [doi:10.1037/0033-2909.114.3.494](https://doi.org/10.1037/0033-2909.114.3.494)

## Supplement

![S1](../results/figures/figS1_one_neuron.png)

**Figure S1. One neuron, h(t+1) = tanh(w h(t)).** (a) Fixed points are where the curve meets the grey
line. (b) Found by the same code that analyses the networks.

![S2](../results/figures/figS2_before_after.png)

**Figure S2. Before and after training.** (a) Training loss. (b) Primary measure, one line per network.
(c) Movement at each delay step, median and interquartile range. Grey: steps 10 to 12.

![S3](../results/figures/figS3_basins.png)

**Figure S3. Basins.** Fraction of 200 random pushes that return. One line per memory. n: networks
with two stable memories; the measure is not applicable to the others.

![S4](../results/figures/figS4_long_run.png)

**Figure S4. Long-run behaviour.** (a) Networks per class. (b) Largest Lyapunov exponent.
(c) Participation ratio of delay activity, steps 1 to 20.

![S5](../results/figures/figS5_behaviour.png)

**Figure S5. Dynamics and accuracy on unseen delays.** (a) By class. (b) Quasi-periodic networks:
accuracy against the smallest distance between the orbits of the two cues (exploratory).

![S6](../results/figures/figS6_robustness.png)

**Figure S6. Robustness sweep.** One point per network. Crosses: failed or lost the task again.
