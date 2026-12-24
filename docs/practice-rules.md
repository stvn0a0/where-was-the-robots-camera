# The practice check: rules fixed before looking at any mark

Nine public recordings of an SO-100 arm, listed in `clips/practice.toml`. Steven marked the shoulder, elbow and wrist in 14 pictures of each, without seeing any prediction. One picture per recording was shown to him twice without telling him.

**What is measured.** The camera, lens, joint errors and delay are solved from the video and its joint log. The arm is then drawn from that answer. For every clear mark, the miss is the distance between the mark and the drawn middle of the joint's round face that looks at the solved camera. All misses are told at 640 by 480.

**A recording is good when all of these hold:**

- the solver gave an answer (a "cannot tell" counts as not good)
- at least 20 of its marks are clear
- the typical (median) miss is 3 px or less

**The check is passed with 5 good recordings of 9.** If some can't be scored, the number needed stays 5.

**Other rules**

- Only marks he called "clear" count. When he saw a picture twice, the first mark counts, and the second only measures how steady his own marking is.
- If his own difference on repeats is over 1.5 px, that's told next to the result, because then a 3 px line partly measures the marking.
- The check is run once. If it fails, one fix is allowed: sharpen the solved camera by lining up the arm's drawn outline with the edges in the video. Then it's run once more and both results are told. There's no third try.
- The refusal limits are in `eval/rules.toml`, and they aren't changed after the marks are opened.

**What this can't show.** These nine recordings were looked at while building, so they aren't a fair test. A wrong camera can also still line up with the picture. The fair test, on recordings nobody has opened, comes later.

**Frozen network:** `runs/finder/finder.pt`, SHA-256 `297820d51c557fad242e9417f54f1832d0328c8bb1b0c55ab8cb3a66578e9dc6`
