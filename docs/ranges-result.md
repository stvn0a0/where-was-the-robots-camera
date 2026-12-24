# Are the error ranges true? Yes for the camera's place, on drawn videos

Every answer comes with a range that should hold the true camera 95 times out of 100. Nobody knows where the cameras of the real recordings stood, so this was checked on drawn videos whose camera is known.

It took two rounds, both on 2026-12-23. The first ranges passed, but they were too careful. So their width was set again on all 400 videos drawn until then, frozen (tag `ranges-frozen-2`), and scored once on 300 new ones. These are the ranges the tool has now:

| 300 new videos, ranges 1.4 times wider | Points alone (C++, and what a browser runs) | Camera also lined up with the outline (Python) | Had to be |
|---|---|---|---|
| Answered videos with the true camera outside the 95% range | 13 of 212 (6.1%) | 2 of 210 (1.0%) | at most 10% |
| Answers, of the 283 videos where the arm can be seen and moves | 201 (71%) | 199 (70%) | at least 50% |
| Typical camera error, answered videos | 0.66 cm | 0.43 cm | |
| Worst tenth is off by more than | 1.8 cm | 1.5 cm | |
| Worst answer | 5.2 cm | 4.4 cm | |

Both columns pass both lines. With the outline the ranges are still too careful, because both columns share one factor and the points alone need it. (11 of the 212 answers are for videos where the arm is hardly seen or hardly moves. They count in the first line and not in the second.)

**It answers when the camera is near.** From far away, a small mistake in the picture is a big one in space, and lens and distance are harder to tell apart. Points alone, videos where the arm can be seen and moves:

| Camera to the arm's base | Answered | Truth outside the range |
|---|---|---|
| under 60 cm | 100 of 104 | 6 |
| 60 to 80 cm | 62 of 76 | 4 |
| 80 to 120 cm | 37 of 89 | 3 |
| over 120 cm | 2 of 14 | 0 |

So the errors above are those of near cameras: typically 59 cm away, against 94 cm for the refused ones.

**One range is still too narrow: the base's rotation.** The lines above are about the camera's place. Every answer also has ranges for the lens, the delay, the joint errors and the give, and those had no line to pass. Points alone, the truth was outside them in 0 to 4.7% of the 212 answers, except for the zero error of the base's rotation: 25 of 212 (11.8%). My guess at the reason: only the points on the base can tell that error, and the base never moves. So the network makes the same mistake there in every picture, while the solver takes pictures of different poses for separate evidence. I haven't tested that. Until it's fixed, read that one range as "about 88%" when the points are used alone. With the outline step on top, the truth was outside in 9 of 210 answers (4.3%), so there it holds.

## The first round

The same check with ranges 1.75 times wider, on 300 other videos (tag `ranges-frozen`):

| | Points alone | With the outline | Had to be |
|---|---|---|---|
| True camera outside the 95% range | 1 of 155 (0.6%) | 0 of 154 (0%) | at most 10% |
| Answers, of the 267 videos where the arm can be seen and moves | 146 (55%) | 145 (54%) | at least 50% |
| Typical camera error, answered videos | 0.56 cm | 0.34 cm | |
| Worst tenth is off by more than | 1.7 cm | 1.2 cm | |
| Worst answer | 3.4 cm | 4.0 cm | |

It passed, but 5% should have been outside, and 1 of 155 is too few to be luck. Ranges that are too wide have a price: the tool says "cannot tell" about videos it could answer.

The narrower ranges didn't make the camera more exact. The typical error went up a little, from 0.56 to 0.66 cm, because harder videos now get an answer too: with the first round's width, the new videos would have come out at 0.57 cm.

## What a drawn video is

80 pictures of a drawn SO-100 or SO-101 arm following a real joint log. Drawn at random: camera, lens (400 to 900 px at 640 wide), bend (-0.10 to 0.05), delay (0 to 200 ms), a zero error of up to 12 degrees per joint, how much the arm gives way (0 to 6 degrees per newton meter), light, colors, background, blur and noise. The network trained on none of these logs, photos or pictures. (One number, how much to trust its own certainty, was set on other drawings that share the background photos of the first 400.) The solver gets only what it gets for a real recording.

The 300 new videos use other parts of the logs (episodes 30 to 49, from the seven practice accounts that have that many), other background photos and other dice than the first 400.

"Can be seen": at least 40 of the 80 pictures show 3 or more of the arm's points. "Moves": the gripper's tip visits places at least 15 cm apart. Both were fixed before any score.

## How the numbers were set

On 100 other drawn videos. The rule for each step was written down before that step's result. One detail was settled after seeing the measurements of step 1: every distance between poses counts the same in the fit. Counting by number of pairs would have kept 20 degrees. The widening would then have come out at 2.05, with the same share answered (56%).

1. **How widely mistakes are shared.** At first 30% of the true cameras were outside. The arithmetic was fine: with made-up mistakes that behave as the solver assumes, 6% were (`made_up` in the script below). The network's own mistakes are shared between much more different poses than assumed. Fitted to what was measured: 25 degrees instead of 20.
2. **The outline fix stays.** It had to lower the typical camera error by 20%, and it lowered it by 47% (0.87 to 0.46 cm).
3. **Widening.** The smallest factor with at most 5% outside, for both columns: 1.75. The points alone needed that much; with the outline, 1.15 would have done.
4. **Widening, second round.** The same rule on all 400 videos, in steps of 0.05: 1.4 (points alone 12 of 251 outside, with the outline 1 of 250). I had already seen a rough table of this when I wrote the rule down again, so this choice wasn't blind. The 300 new videos were.

Why the first try came out too wide: only 57 of the 100 tuning videos got an answer at that width, and 5% of 57 is fewer than three videos. Two or three unlucky ones decide the factor.

Both sets of 300 were drawn partly or fully before their freeze, to save time, but nothing was solved or scored on them until after it.

To repeat the tuning: the commands are at the top of `eval/tune_ranges.py`. The scored videos can't be scored again with other rules by accident, the script refuses.

## The ten worst of the new 300

Sorted by how far the truth lies toward the edge of the range (above 1.00 is outside). Points alone:

| Video | Off by | Share of the range | In the picture |
|---|---|---|---|
| 1 | 1.3 cm | 1.41 | arm on a rough stone pattern, things right behind it |
| 87 | 3.3 cm | 1.36 | dark violet arm on a dark blue table |
| 295 | 1.6 cm | 1.33 | very close, the upper arm cut off |
| 116 | 3.9 cm | 1.26 | strongly blurred |
| 117 | 0.6 cm | 1.24 | arm blown out |
| 193 | 4.7 cm | 1.19 | seen straight from the front, blurred and blown out |
| 235 | 1.3 cm | 1.14 | black arm in the dark |
| 148 | 1.1 cm | 1.10 | very close, half of the arm cut off |
| 113 | 1.4 cm | 1.06 | blue arm on a table covered with a photo of flowers |
| 288 | 2.7 cm | 1.06 | arm on a busy, checkered table |

They have no single cause that I can see. The network's mistakes are larger in most of them (typically 1.2 times its own estimate, against 1.04 in the others), and more of each mistake stays the same for the whole video (0.82 against 0.56).

## What this doesn't show

- **The drawn arms are wrong in the ways the solver knows.** Each has one constant error per joint and gives way in proportion to its weight, which is exactly what the solver solves for. Real arms can be wrong in other ways. Three of the nine practice arms (cscsxx, mwuqiu, voic) miss by 3.4 to 6.8 px when folded at rest, and I don't know why yet (`practice-result.md`). One of them, cscsxx, still gets an answer, with the narrowest range of all nine: 1.9 cm. Nothing here shows that this range is true.
- **Drawn arms aren't real arms.** The network was trained on drawings by the same program, so its mistakes on real recordings may be bigger or shared differently. The final test on ten unseen recordings (`final-result.md`) can't settle that: nobody knows where those cameras stood.
- **The outline column is flattered.** The outline it lines up comes from the same 3D model as the pictures. On the nine practice recordings the fix moved the camera by 0.2 to 2.8 cm, and nobody can say whether that was closer.
- **The delay's range can be too narrow on real video.** Seen on the practice recording dice2 with the points alone: its first 4.7 seconds put the video 53 to 66 ms behind the log, all 9.3 seconds put it 34 to 48 ms behind. Two 95% ranges that don't overlap can't both be right. Perhaps the lag isn't constant there. I haven't looked into it further.
- **Not tried:** arms with stickers, hands reaching in, lenses that bend more than -0.10, a camera that moves.
- **The practice recordings.** With these ranges the tool answers six of the nine (dice2, dorayaki, rasmus, dragon, cscsxx, mohamedal). With the first round's it was four, and with the untested ones before that, eight.
