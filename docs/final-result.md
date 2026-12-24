# The final test: passed, with exactly the 5 good recordings it needed

> In this public copy, `clips/final.toml` names only the recordings that were used. The full list with the reason for every account that was passed over, and the commits and tags mentioned here, are in the private working repository.

Run once, on 2026-12-23, by the rules in `final-rules.md`. Ten public recordings from ten accounts whose recordings this tool had never been run on. Steven marked shoulder, elbow and wrist in 14 pictures of each without seeing any prediction. Tool, network and rules had been frozen before anybody opened one of these recordings (tag `final-frozen`). What was changed afterwards, before the marks, was where recordings come from; `final-rules.md` says why.

| Recording | Clear marks | Miss | The tool says | Camera to the arm's base | 95% range reaches | Good? |
|---|---|---|---|---|---|---|
| r01 | 42 | 4.26 px | cannot tell: the points don't match this arm | | | no |
| r02 | 35 | 1.33 px | cannot tell: near or far | 80 cm | 17 cm | no |
| r03 | 40 | 10.52 px | cannot tell: near or far | 79 cm | 46 cm | no |
| r04 | 42 | 3.11 px | cannot tell: near or far | 75 cm | 8 cm | no |
| r05 | 42 | 1.44 px | cannot tell: near or far | 64 cm | 10 cm | no |
| r06 | 35 | 1.71 px | answer | 47 cm | 2 cm | **yes** |
| r07 | 33 | 1.65 px | answer | 76 cm | 4 cm | **yes** |
| r08 | 38 | 1.98 px | answer | 67 cm | 3 cm | **yes** |
| r09 | 42 | 2.48 px | answer | 41 cm | 2 cm | **yes** |
| r10 | 27 | 2.05 px | answer | 85 cm | 6 cm | **yes** |

A miss is the typical (median) distance between a clear mark and the arm drawn from the solved camera, at 640 by 480. A recording is good with an answer and at most 3 px. For a refused recording, the miss and the camera belong to the best guess, which the tool doesn't stand behind.

Shown the same picture twice, Steven's own clear marks were 1.63 px apart (27 pairs). So part of every miss is the marking.

## What this says

**When the tool answered, the drawn arm was on the real one: 5 of 5.** Five are few. The marks also can't prove the camera's place, only that the drawing fits.

**It answered on half.** Exactly on the line: one good recording fewer, and this would be a failed test. A tool that really works on half of all such recordings passes this test about 6 times in 10, and 5 of 10 fits a true share anywhere from 19% to 81%.

**Finding the joints isn't what holds it back.** The network was never trained on a real picture of this arm, only on drawn ones. On these ten real arms its shoulder, elbow and wrist are typically 1.3 to 2.9 px from the marks, in every recording (measured to the nearer of the joint's two faces, so a little flattering).

## Do the refusals make sense?

- **r02 and r05: yes, and they show why a good fit isn't enough.** The drawn arm lies within 1.5 px of the marks, better than on any answered recording. Still, a near camera with a wide lens and a far one with a narrow lens fit about equally well, and the camera could be 17 or 10 cm from the best guess. The rules allow 8 and 6 cm at these distances.
- **r04: a close call.** 8.3 cm where 7.5 were allowed, with a miss just over 3 px.
- **r01: yes.** The upper arm has another shape than the SO-100 in the arm model. That was noted before the marks: its description says SO-100, so by the rules it stayed in.
- **r03: right to refuse, but for the wrong reason. The video is mirrored,** as some webcam software does. The network's joints are 2.2 px from the marks, but no camera can make a mirrored arm fit the log. The tool only said that near and far fit about equally well. Flipped left to right, the misfit falls from 4.9 to 1.6 px and every joint error is 3 degrees or less (points alone, tried after the verdict). It would still have been refused, with 21 cm.

In one picture of r03 the marks for shoulder and wrist are swapped. They were left as they are. It's the only such picture in the ten.

## What each part is worth

The same ten recordings and marks, with parts of the solver left out. Points alone, without the outline step, tried after the verdict (`python -m eval.simpler marks`). For refused recordings the best guess is scored.

| | Typical recording | Within 3 px |
|---|---|---|
| The whole solver | 2.0 px | 8 of 10 |
| A guessed lens (60 degrees wide) | 3.0 px | 5 of 10 |
| No delay between video and log | 3.1 px | 5 of 10 |
| The log's angles taken as they are | 4.1 px | 2 of 10 |
| All three left out | 5.2 px | 1 of 10 |

This is about the drawing, not the camera's place. How far off the camera gets is in `comparison.md`, on drawn videos.

## Three checks without marks

No pass or fail, decided on beforehand (`python -m eval.final_checks`).

**The video delayed by 100 ms on purpose: does only the delay change?** Yes. The solved delay grew by 97 to 106 ms in all ten recordings. In the five answered ones the camera moved by 0.02 to 0.4 cm. In the refused ones it moved by up to 0.6 cm, and by 4.7 cm in r03, the mirrored one.

**The first and the second half of a recording: the same camera?** Where both halves got an answer, yes, and within their ranges:

| | Halves apart by | Both answered? |
|---|---|---|
| r06 | 0.4 cm | yes |
| r08 | 0.1 cm | yes |
| r10 | 1.4 cm | yes |
| r07 | 1.7 cm | no, the first half was refused |
| r09 | 0.7 cm | no, the second half was refused |

Among the five refused recordings, both halves were refused as well. Four of them agree within their wide ranges. r01, the arm of another shape, doesn't: 29 cm apart, 1.6 times what its ranges allow. This check is a mild one. Both halves come from the same network and arm model, so a mistake they share doesn't show.

**A second fixed camera of the same recording: the same joint errors?** Seven recordings have one, but only for r08 did both cameras get an answer. There all five joint errors agree within their ranges, and they differ by 0.1 to 0.9 degrees. That's the strongest kind of agreement here, because the two cameras see the arm from different sides, but it's one recording. In r05 the second camera gets an answer although the first was refused, and in r09 it's the other way round. In the other four, both were refused.

## Where the ten come from

331 accounts were read, 12 recordings taken: these ten and two spares that weren't needed. The other 319 accounts:

| | Accounts |
|---|---|
| Joints not visible well enough in 60% of the pictures, or the camera sits on the arm or moves | 158 |
| Only other robots, by their own description | 122 |
| Can't be used: files missing, two arms in the log, newer software with another zero, not in degrees | 32 |
| A person is recognizable, or a second arm next to the first | 4 |
| Good enough, but the same arm or desk as a practice recording | 3 |

So the result is about recordings in which a person could mark the arm. It says nothing about how often that's the case.
