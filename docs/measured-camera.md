# One camera that somebody measured: 3.3 cm off, and the range missed it

On drawn videos the truth is known, on strangers' recordings it isn't. In between there's one real recording whose camera was measured: trial N04-012 of [so101-sim2real-drift](https://github.com/binary-core-llc/so101-sim2real-drift) (Apache-2.0), an SO-101 filmed by a Logitech C920. The authors found the camera with a printed board pushed against the arm's base, so their number doesn't depend on any joint reading. They checked that the base hadn't moved before this trial.

The comparison (`eval/measured_camera.py`) was written and committed before the tool ran on the recording. It ran once, with the tool as frozen for the final test.

| | Measured | This tool | Its 95% range |
|---|---|---|---|
| Camera, from the arm's base | 21.8, 32.3, 44.3 cm | 24.7, 33.8, 45.2 cm | up to 4.1 cm from its middle |
| Lens (at 640 wide) | 631 px | 678 px | 645 to 713 px |
| Looks down by | 55.0 degrees | 54.6 degrees | |
| Compass direction | -81.6 degrees | -88.4 degrees | |
| Zero error of the base's rotation | not known | -5.7 degrees | -9.2 to -2.3 degrees |

**It answered, 3.3 cm off with the camera 59 cm away, and the truth is outside its range** (1.4 times as far as the range reaches in that direction). The lens is 8% too long, and its range misses the truth too. A 95% range may miss once in 20 times, but one recording can't tell bad luck from a range that's too narrow.

## Why

I held each camera fixed, fitted only the joint errors, the delay and the give to the network's points, and compared (`python -I eval/measured_camera.py why`):

| Camera | The network's points are typically off by |
|---|---|
| the measured one | 6.7 px |
| the tool's | 5.1 px |

Drawn over the pictures, both put the arm almost in the same place. So the network's points are the weak part here, not the arithmetic after it: it says it's within about 2.6 px, and it's off by two to three times that, in the same way over many pictures. On the practice recordings the typical miss was 1.6 to 3.1 px.

Two things make this recording unusual for the network. The arm carries a camera bracket and a loose cable that no training picture had, and most of the time half of the arm is outside the picture. I haven't tested which of the two matters.

The tool refuses at a typical miss of more than 6 px. This one had 5.1 px, under it but not by much. A stricter limit would have refused it, but moving the limit after seeing this would be fitting the rule to the case. It stays as it is for the final test.

## What had to be right for this comparison

- **Units.** Their joint readings aren't degrees but percent of each joint's calibrated range. The ranges of their arm are in their `PREREGISTRATION_v2_addendum.md`.
- **Whose zero point.** Their positions are told in their simulator's frame. A dump of that simulator (`results/c1/frames_sim.json`) says where the shoulder joint is for a known angle, which gives the place of the base: (-0.0658, 0.0208, 0.0325) m, not turned. From there, my arm model puts every joint down to the wrist within 0.1 mm of theirs.
- **Pictures.** There's one picture for each joint reading, 0.65 s apart.

Two more of their clips are public, with 25 and 31 pictures. The tool needs 40, so it would refuse both.
