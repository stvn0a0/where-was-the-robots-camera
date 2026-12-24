# What each part is worth, and what other tools do

Two questions a reader should ask. Does the solver need all its parts? And isn't there a tool for this already?

## One part left out at a time

The last 300 drawn videos (`ranges-result.md`), after their score was in. In each row the solver gets the same points and holds some of its unknowns at a fixed value. Shown is how far the camera is off, for the 201 videos the whole solver answers and for all 283 in which the arm can be seen and moves. To repeat it: `python -m eval.simpler`.

| | 201 answered: typical | worst tenth | all 283: typical | worst tenth |
|---|---|---|---|---|
| The whole solver | **0.6 cm** | 1.8 cm | 0.9 cm | 4.5 cm |
| The lens is guessed (60 degrees wide, no bend) | 8.2 cm | 22.0 cm | 11.1 cm | 28.0 cm |
| The video's delay is ignored | 1.3 cm | 3.7 cm | 1.8 cm | 8.9 cm |
| The logged angles are taken as they are | 6.5 cm | 19.1 cm | 8.4 cm | 27.5 cm |
| All three | 10.5 cm | 24.2 cm | 13.3 cm | 31.1 cm |

So the lens and the joint errors decide, and the delay matters less. The sizes of the made-up joint errors, delays and lenses are my choice, though. An arm that was calibrated yesterday loses less by trusting its log.

The same on the final test's ten real recordings, against hand marks and so in pixels, is in `final-result.md`. There, trusting the log's angles costs the most (4.1 px instead of 2.0), and a guessed lens and an ignored delay about the same (3.0 and 3.1). Pixels are kind to a wrong lens, as the next paragraph shows.

A guessed lens is also the error that's hardest to notice. The points are then typically missed by 2.6 px instead of 1.5, which still looks fine drawn over a picture, with the camera 8 cm off.

## Two other tools

Both find a fixed camera from a robot's own recordings. I ran both with their code unchanged.

- **[pop-so101](https://huggingface.co/khanhnd61/pop-so101)** (Apache-2.0) looks for the orange pixels of the arm and moves the camera until the drawn arm covers them. It solves the lens and the joint errors too. It needs an orange SO-101.
- **[Antares](https://github.com/yih0nk/antares)** (MIT, at c28b031) finds what moves in the video and moves the camera until the drawn arm's outline covers it. It solves the camera's place and the width of its view. The joint angles are taken as given. Its main job is something else, fitting a simulator to an arm, and it's made for a dataset of at least five recordings. Here it got a single one.

**On the one recording with a measured camera** (`measured-camera.md`):

| | Camera off by | Lens (measured: 631 px) | Says how sure it is |
|---|---|---|---|
| This tool | 3.3 cm | 678 px | yes, and it was too sure |
| pop-so101 | 3.8 cm | 653 px | no |
| Antares | 4.9 cm | 613 px | no, but tells how well the outline fits |

One recording doesn't rank three tools. They're about equally good here, and pop-so101's lens is closer than mine.

**On drawn videos**, Antares only (they show SO-100 arms and other colors as well, which pop-so101 can't use). The first 30 of the 300 in which the arm can be seen and moves:

| Camera off by | Typical | Worst tenth |
|---|---|---|
| This tool, all 30 | 1.3 cm | 4.5 cm |
| This tool, the 22 it answers | 0.7 cm | |
| Antares, with the logged angles | 20 cm | 62 cm |
| Antares, handed the true angles | 19 cm | 64 cm |

The last row is there to be fair. The drawn arms have joint errors of several degrees and a delay, and Antares doesn't claim to handle those. But that isn't the reason.

Antares scores a camera by how well the drawn arm covers what moved in the video. That score, on its own 12 checking pictures, sorts the 30 videos into three groups of similar size:

- In 10, what moved was found badly: even the true camera covers less than half of it.
- In 8, its wrong camera scores as well as the true one, so there's nothing left to choose by.
- In 12, the true camera scores higher, and the search didn't get there.

Its README says as much, and says it well: "Camera fits are loose in depth, and are fits, not measurements. Silhouettes pin the viewing direction but trade distance against field of view: on a synthetic video from a known 55° camera the fit landed at 71° and 14 cm closer, with the overlay still lined up."

An outline alone has that problem in any tool. That's why my own outline step (`src/armcam/outline.py`) only adjusts a camera that the joints have already put in about the right place.

**What this doesn't show.** The drawn videos are my own, and my network was trained on drawings of the same kind. Antares was made for real recordings, and for several of them at once. On its own examples it reports overlaps of 0.64 to 0.83; here it's typically 0.67. On the real recording above it was only 1.6 cm behind.

To repeat it: `python -m eval.other_antares drawn 30`, `… helped 30`, `… why`, `… measured`, and `eval/other_pop.py`.

## Not compared

- **CalibAll**, the closest research project, needs a much larger setup (several big pretrained networks). I haven't run it, so I say nothing about how it would do.
- **A printed board in the picture** is still the best way if you can walk up to the robot. This tool is for recordings where you can't.
