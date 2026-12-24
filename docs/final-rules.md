# The final test: rules fixed before opening any of its recordings

> In this public copy, `clips/final.toml` names only the recordings that were used. The full list with the reason for every account that was passed over, and the commits and tags mentioned here, are in the private working repository.

Ten public recordings of an SO-100 arm, from ten accounts whose recordings this tool has never been run on. The rules, the tool and the trained network were frozen first (git tag `final-frozen`). The code refuses to download anything from these people before that tag exists.

**Where the recordings come from was changed once after that**, before anybody marked anything and before the tool ran on any of them. See "What was changed" below.

## Picking the recordings

The collection holds recordings from 55 accounts. Nine were used for building and are out. The other 46 stand in `clips/final.toml` in a random order fixed by a seed.

After them come the accounts of the collection's two follow-ups that aren't in an earlier one, 77 and 208, each list in a random order from the same seed. (Added on 2026-12-23.)

Going down that list, for each account:

1. Its datasets are put in a random order too (same seed, plus the account's name). Up to three are looked at, always the first recording of each.
2. From every camera, one picture per second is looked at. No prediction is made or shown.
3. The recording is taken when **all** of these hold for one camera (the first by name, if several do):
   - the camera doesn't move
   - exactly one arm is in view
   - no person is recognizable, and nothing private is readable
   - in at least 60% of the pictures, shoulder, elbow and wrist can all be seen clearly enough to mark: the round face of the joint has a visible edge
   - neither the arm nor the desk is one from the practice recordings, or from a recording picked earlier (added on 2026-12-23)
4. Otherwise the account is passed over, and the reason goes into `clips/final.toml`. A recording is passed over too, with that reason, when it can't be read (missing file, broken video, angles not in degrees, video and log of different length) or when its own description says the arm isn't an SO-100. The same goes for logs from newer LeRobot software (joint names ending in `.pos`, or a robot called "follower"): they count the angles from another zero, and this test assumes the older one. (Added on 2026-12-23.)

Thirteen are picked, ten and three spares, or fewer spares if the list runs out. The list is saved before anybody marks anything.

### What was changed, and why

The 46 accounts of the first collection gave seven recordings, not ten. In most of the others the arm is cut off at the top of the picture, or the camera sits on the arm.

Looking at the seven showed a second problem: different accounts aren't always different people. One of the seven shows the same arm on the same desk as the practice recording dorayaki, another the arm and desk of mohamedal, and a third a different arm at that same desk. "Never seen before" wouldn't have been true for them.

So two things were changed on 2026-12-23: a desk or arm counts only once and never if it's from the practice recordings, and the list goes on through the two follow-up collections. That leaves four of the seven. What "clear enough" means, the marking, the pass line, the tool and the network stayed as they were. The commit with this change is older than the first look at any recording of the follow-ups.

The line about newer LeRobot software was added when the reading had reached place 145, in the third collection. Until then no such recording had been taken: the two that had been opened were already out because their angles aren't in degrees.

The list was read to its end: 331 accounts, **twelve recordings, so ten and two spares**. In the very last account, one camera of the second dataset and the third dataset weren't opened, because the downloads had reached their limit of 4 GB. Six of the eight new recordings are close to the 60% (`clips/final.toml` has the reasons for all the others). Someone who judged a bit more strictly would have had fewer than ten.

Known beforehand: r01's arm looks unusual (green and orange, slimmer links than usual). Its description says SO-100, and by the rules that decides.

## Marking

Steven marks shoulder, elbow and wrist in 14 pictures of each recording, the same way as in the practice check: "clear", "estimate" or "can't see". In the first ten recordings one picture comes twice without telling him. He sees no prediction.

A recording needs at least 20 clear marks. The first ten on the list that have them are the test. That's settled by the marks alone, before the tool runs on any of them.

## Scoring

As in the practice check (`practice-rules.md`): the arm is drawn from the solved camera, and the miss is the distance between a clear mark and the drawn middle of the joint's round face that looks at the solved camera, at 640 by 480.

**A recording is good** when the tool gives an answer and the typical (median) miss is 3 px or less. "Cannot tell" counts as not good.

**The test is passed with 5 good recordings of 10.**

Before it runs, `python -m eval.final check` makes sure that the marks are complete and that there's only one finished file of them. Then `python -m eval.final score` runs it.

It runs once. The scoring script refuses a second run, and refuses to run if the tool or the network differs from the frozen one. There's no fix and no second try on these recordings. If the solver crashes on a recording, that's a miss. If the PC stops the run (graphics card full, power cut), no result has been saved yet, and it's started again. Nothing may be changed in between.

## What gets published, whatever it is

- every recording's miss, number of clear marks, and answer or refusal with its reason
- how many accounts were passed over, and why
- how far apart Steven's own marks are on the repeated pictures
- three checks without pass or fail:
  - two fixed cameras of the same recording, where there are two (which one is the second is written into `clips/final.toml` before any marks): do they find the same joint errors, within their ranges?
    (Known beforehand: from the points alone, the range for the base's rotation is too narrow. On drawn videos it missed the truth in 25 of 212 answers, 12%. This test uses the outline too, and there it was 9 of 210, 4%. So that weakness is no excuse here. Corrected on 2026-12-23, before any marks.)
  - the first and second half of a recording: do the two cameras agree within their ranges?
  - the video delayed by 100 ms on purpose (or as close as whole pictures allow): does only the delay change?

## What this can't show

- A wrong camera can still line up with the picture. Marks test the drawing, not the place of the camera. For the place there are the drawn videos (`ranges-result.md`) and one recording whose camera was measured.
- 5 of 10 is a low line, and ten recordings are few. If the tool really worked on half of all recordings, it would still fail this test about 4 times in 10.
- Recordings where the joints can't be seen are passed over, so the result is about recordings where a person could mark the arm, not about all of them.
