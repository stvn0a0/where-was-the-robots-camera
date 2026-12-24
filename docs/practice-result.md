# The practice check: failed, 4 good recordings of the 5 needed

Run on 2026-12-23 by the rules in `practice-rules.md`, which were frozen before the marks were opened (tags `practice-frozen` and `practice-fix-1`). It was run twice, as the rules allow: once as frozen, once after the one allowed fix.

| Recording | Clear marks | First run | After the fix | Good? |
|---|---|---|---|---|
| dice2 | 42 | 1.51 px | 1.56 px | yes |
| rasmus | 32 | 1.50 px | 1.58 px | yes |
| dragon | 28 | 2.07 px | 1.92 px | yes |
| mohamedal | 36 | 2.02 px | 1.94 px | yes |
| dorayaki | 34 | 3.30 px | 3.23 px | no, over 3 px |
| cscsxx | 15 | 2.27 px | 2.42 px | no, under 20 clear marks |
| voic | 3 | 3.70 px | 4.63 px | no, under 20 clear marks |
| mwuqiu | 2 | 4.09 px | 3.61 px | no, under 20 clear marks |
| aractingi | 1 | 2.21 px | 1.63 px | no, refused (the arm barely moves), and under 20 clear marks |

The marker's own difference when shown the same picture twice: 1.29 px.

**Why dorayaki failed.** The point finder is fine there: its joints are 2.0 px from the marks. The solved arm is within about 1 px of those joints in every working pose, but 10 px off at the elbow when the arm lies folded back at rest. The shoulder's zero error changes by a further 5.3 degrees in that pose. On five other arms it changes by 0.5 to 2.5 degrees. Play in the gears would explain it, but that isn't proven. The solver assumes that each joint has one constant error. Leaving the resting frames out moves the camera by 0.7 cm, so the camera itself hardly suffers.

**The one fix didn't help much.** Lining up the drawn outline with the video's edges cuts big camera errors on drawn videos (from 15, 7 and 18 cm to about 1 cm), but on these nine recordings the cameras were already close, and it moved them by 0.2 to 2.8 cm.

**A weakness in the rules themselves.** Four recordings had too few clear marks, mostly because the arms are black, blown out or cut off. That left five that could be scored, and all five had to be good. The result still counts as a fail.

## What was changed after the check

The verdict above stands, and these recordings' marks won't be used again. The final test decides: 10 recordings the tool has never been run on.

The solver now also asks how much a joint gives way under the arm's own weight: one number, in degrees per newton meter. Folded back at rest, the upper arm's weight no longer pulls on the shoulder (0.6 newton meters while working, about 0 at rest). An arm with loose gears then sits a few degrees higher than its log says.

It was checked on 18 other videos: the next two episodes after each practice episode. Nobody marked them, so the drawn joints are compared with the joints the network found, in pixels. The question was written down first: is the miss lower at rest, without being more than 0.2 px higher while working? To repeat it: `python scripts/check_give.py`.

| Arm | Give in its three videos | Miss at rest, constant error -> give (two new videos) | Miss while working |
|---|---|---|---|
| dorayaki | 6.8, 5.0, 5.4 | 4.4 -> 2.4 and 4.0 -> 2.1 | 2.1 -> 2.0 and 2.6 -> 2.8 |
| mohamedal | 2.3, 3.8, 3.1 | 3.2 -> 3.1 and 3.8 -> 3.5 | 1.9 -> 1.7 and 1.7 -> 1.5 |
| cscsxx | 1.4, 1.3, 1.5 | 5.8 -> 5.8 and 6.5 -> 6.5 | 1.7 -> 1.8 and 1.9 -> 2.0 |
| rasmus | 1.1, 1.1, 0.8 | 2.2 -> 2.3 and 2.5 -> 2.5 | 2.0 -> 1.9 and 1.8 -> 1.8 |
| mwuqiu | -0.3, -0.6, 1.3 (0 inside every range) | 4.7 -> 4.8 and 6.7 -> 6.8 | 2.9 -> 2.8 and 2.6 -> 2.7 |
| voic | 0.6, -0.6, 0.7 (0 inside every range) | 4.5 -> 4.6 and 3.5 -> 3.4 | 3.4 -> 3.4 and 3.2 -> 3.2 |
| dragon | 0.7, 0.5, -0.1 (0 inside every range) | 1.7 -> 1.7 and 1.8 -> 1.8 | 2.4 -> 2.3 and 2.9 -> 2.9 |
| dice2 | 0.2, 0.3, 0.2 (0 inside every range) | 2.4 -> 2.4 and 2.3 -> 2.3 | 1.7 -> 1.7 and 1.5 -> 1.5 |
| aractingi | can't tell, the arm barely moves | it never rests | 1.7 -> 1.7 and 1.9 -> 1.9 |

So it helps one arm a lot, one a little, and does next to nothing for the other seven. The amount repeats from video to video of the same arm, as a property of the arm should. It is not proof of loose gears.

**Three arms still miss by a lot at rest:** cscsxx (5.8 and 6.5 px), mwuqiu (4.8 and 6.8) and voic (4.6 and 3.4). The give doesn't explain those, and what does isn't known yet.

**Where it falls short.** Taking dorayaki's answer from the practice video and using it on the two new ones without solving again halves the miss at rest (5.4 -> 2.0 and 5.2 -> 2.0) but makes the working poses worse (2.7 -> 3.1 and 3.3 -> 4.1). The give, or something else in that setup, isn't exactly the same from video to video.
