# Where was the robot's camera?

**[Try it in your browser: camera.stvn0a0.dev](https://camera.stvn0a0.dev)** · [Case study](https://stvn0a0.dev/work/robot-camera/)

![A green robot arm, twice, with the outline each of two cameras would see drawn over it. In the first picture both outlines fit. When the arm moves, the second one comes off.](docs/two-cameras.gif)

<sub>The recording is “dice2” by Bartm3 (Apache 2.0), shortened, cropped and made smaller, with the outlines drawn over it.</sub>

People share thousands of robot arm recordings. In a random sample of 198, no description file said where the camera stood ([how I checked](docs/why-it-matters.md)). This tool works that out from the plain video and the arm's own log of its joint angles, and says "cannot tell" when the video doesn't settle it.

It solves for the camera's place, its lens, the errors in the logged angles and the video's delay, all at once, and tells how sure it is of each.

On ten strangers' recordings it gave five good answers, exactly the five it needed to pass, and said "cannot tell" on the rest. I wrote the program that draws the training pictures, the training, the solver (in Python and again in C++20) and the page. Off the shelf are the arm's 3D model, MuJoCo, and the ResNet-34 trained on ImageNet that the network started from.

## Does it work?

**The final test: 5 good recordings of 10, exactly the 5 it needed to pass.** Ten strangers' recordings the tool had never been run on, marked by hand without seeing a prediction, scored once.

- It answered on five. There, the drawn arm is typically 1.7 to 2.5 px from the marks (at 640 by 480).
- On the other five it said "cannot tell". One of those videos turned out to be mirrored, which the tool didn't notice.
- Ten recordings are few: this result fits a tool that works on anything from 19% to 81% of such recordings.

All ten, and whether the refusals make sense: [docs/final-result.md](docs/final-result.md).

**Can its error ranges be trusted? On drawn videos, for the camera's place, yes.** On 300 of them, where the camera is known, the true camera was outside the 95% range in 13 of 212 answers (6%) from the joints alone, as in the browser, and in 2 of 210 (1%) with the outline step that the Python tool adds. One range is too narrow: from the joints alone, the base's rotation missed the truth in 25 of 212 (12%). It answered 71% of the videos where the arm can be seen and moves: nearly all with the camera within 60 cm of the arm, and 2 of 14 beyond 1.2 m. How that was tested: [docs/ranges-result.md](docs/ranges-result.md).

**On real video, they can be too narrow.** On the one real recording whose camera somebody measured, the answer was 3.3 cm off with the camera 59 cm away, and the true place was outside the range: [docs/measured-camera.md](docs/measured-camera.md).

**The first check failed.** On nine practice recordings four came out well, and five were needed. What went wrong and what changed: [docs/practice-result.md](docs/practice-result.md).

What each part of the solver is worth, and how two other tools do on the same recordings: [docs/comparison.md](docs/comparison.md).

## How it works

1. **Learn the arm from drawings.** A neural network practiced on 60,000 drawn pictures of the arm, with random cameras, colors, light and clutter. It never saw a real photo of the arm in training.
2. **Find the joints.** In every picture of the recording it finds 12 points on the arm, and says how sure it is of each.
3. **Move the camera until it fits.** The solver looks for the camera, lens, angle errors and delay with which the arm, bent the way its log says, lands on those points in all pictures at once.
4. **Ask what else would fit.** If a near camera with a wide lens and a far one with a narrow lens fit about equally well, the answer is "cannot tell".

## Check it yourself

With only [Node.js](https://nodejs.org) 22.7 or newer, in a few seconds:

```
git clone https://github.com/stvn0a0/where-was-the-robots-camera.git
cd where-was-the-robots-camera
node --test tests/*.test.mjs
```

The browser's solver works out the green arm's camera again and compares it with the saved answer. Expect 37 tests passed and 7 skipped.

The whole tool on the same recording, after the install below and with the trained network in place:

```
python -c "from armcam.clips import load_clip; load_clip('dice2')"
python scripts/my_recording.py data/collection/Bartm3/dice2 image2
```

It should say "The camera stood 60 cm from the arm's base, give or take 4 cm." Nobody measured this camera, so that checks the install, not the answer. It took about 30 seconds on a desktop PC (Ryzen 7 7800X3D) without a graphics card, and 16 with one (RTX 4080 Super).

## Your own recording

```
pip install -e ".[site]"
python scripts/my_recording.py path/to/dataset front
```

The first argument is the folder of one [LeRobot](https://github.com/huggingface/lerobot) dataset, the second the name of the camera. It prints the answer with its 95% ranges and saves a picture with the solved arm drawn over the video. **Look at that picture:** if the outline isn't on the arm, don't use the answer.

It needs:

- Python 3.14 or newer, and git. The Python part was tried on Windows 11. The C++ solver and the Node tests also run on Ubuntu 24.04, whose own Python is too old.
- about 290 MB of downloads and 1.3 GB of disk for the Python packages (on Windows). A graphics card is optional, and the PyTorch that pip installs on Windows doesn't use one.
- an SO-100, or an SO-101 with `--arm so101 --angles old` or `new`. The final test had only SO-100 recordings. **The tool doesn't always notice the wrong `--arm`:** an SO-100 recording solved as an SO-101 with `--angles old` still got a confident answer, 58 cm instead of 60. With `--angles new` it was refused.
- a camera that stands still beside the arm, not one that rides on it
- a v2 dataset with the joints in degrees. Recent LeRobot versions store them differently.
- the trained network: [download finder.pt](https://github.com/stvn0a0/where-was-the-robots-camera/releases/download/v1.0/finder.pt) (98 MB) and put it at `runs/finder/finder.pt`. Or make your own with `src/armcam/draw.py` and `src/armcam/train.py`.

## The solver, twice

The solver exists in Python (`src/armcam/solve.py`) and in C++20 (`cpp/`). Both read the same problem as JSON and give the same answer. The C++ one also runs in a browser: 294 KB, and about 0.2 seconds for the green arm's recording on a desktop PC.

It needs CMake 3.24 or newer (`pip install cmake` is enough) and a C++20 compiler. The second line takes a ready-made problem from the page.

```
cmake -S cpp -B cpp/build && cmake --build cpp/build --config Release
python -c "import json; json.dump(json.load(open('site/solve/dice2.json'))['problem'], open('problem.json', 'w'))"
cpp/build/armcam-solve problem.json > answer.json
```

How to build it for the browser is at the top of `cpp/CMakeLists.txt`.

## The page

`site/` is the page at [camera.stvn0a0.dev](https://camera.stvn0a0.dev), without a server behind it: guess which of two cameras is right, solve five recordings in your browser, and see all ten results. `page/build.py` fills in the test's results from the saved result files. The numbers typed by hand are compared with the reports in `docs/` by the tests. To look at it, serve the folder with any web server that supports range requests. `wrangler.jsonc` and `page/host.js` put it on Cloudflare, whose file server sends only whole files, while iPhones ask for a video in pieces.

## Running the checks

```
pip install -e ".[site,dev]"
python -m pytest
node --test tests/*.test.mjs
```

The tests for the C++ and browser builds are skipped where those can't be built, and the ones that need the videos, the trained network or the working repository's tags where those are missing. `pytest --download` fetches the public files that some tests need.

## Who did what before

- The closest hobby projects: [Antares](https://github.com/yih0nk/antares), [pop-so101](https://huggingface.co/khanhnd61/pop-so101) and [demodyne](https://github.com/shoggi211/demodyne). The first two find a camera from recordings of these arms too, and are compared in [docs/comparison.md](docs/comparison.md).
- [Simple EasyHeC](https://github.com/StoneT2000/simple-easyhec) finds the camera of an SO-100 whose lens is known.
- From research: [CalibAll](https://github.com/SII-dannyXSC/CalibAll) is the closest. [SyncHeC](https://arxiv.org/abs/2611.02999) solves the camera and the delay with a depth camera and a known lens, [OmniCalib](https://arxiv.org/abs/2609.19582) the cameras and joint errors of a humanoid robot, and [OVOK](https://arxiv.org/abs/2611.32185) reads a robot's pose from video.
- Training on drawn robots is an idea from [DREAM](https://github.com/NVlabs/DREAM).

Each piece exists somewhere. What I didn't find, last searched on December 23, 2026, is a tool that solves lens, camera, joint errors and delay together from plain video of these arms, with error ranges checked against known answers and a clear "cannot tell".

The arm's 3D model comes from [The Robot Studio](https://github.com/TheRobotStudio/SO-ARM100) by way of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0). The recordings are from the [LeRobot community datasets](https://huggingface.co/HuggingFaceVLA) (Apache 2.0). Everybody whose recording is shown is named at the bottom of the page. The licenses of everything built into the page, Eigen and JSON for Modern C++ among them, are in [site/licenses.txt](site/licenses.txt).

## About this copy

I built this in a private repository. Its history shows that the rules and the frozen tool are older than the marks and the test, but it also lists all 331 accounts I went through and why most were passed over. Nobody asked those people, so this copy leaves them out and starts without that history.

## License

My code is under the [MIT license](LICENSE). The recordings, the arm's 3D model and the libraries keep their own licenses, listed in [site/licenses.txt](site/licenses.txt). The trained network started from [torchvision's](https://github.com/pytorch/vision) ResNet-34 trained on ImageNet.

Made by Steven Chen.
