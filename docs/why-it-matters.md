# Does anybody say where the camera stood?

Two numbers on the page come from here.

## 198 datasets, none with a camera position or lens

Counted on 2026-12-22, before the tool was designed.

- The public list of datasets on Hugging Face had 13,450 with "so100" or "so101" in the name, from 2,713 accounts.
- Without those that have "eval" or "test" in the name (recordings of a robot being tested, not of a person showing it something), 8,246 were left, from 1,942 accounts.
- 200 of them were drawn at random, at most one from each account. Two couldn't be read, so the sample is **198**.
- Read was each dataset's description file, `meta/info.json`, which lists its cameras, picture size and joints.

None of the 198 lists a camera's position or lens there. 184 have at least one camera that isn't named after the wrist, so probably one that stands still, and 153 have two cameras or more.

What this doesn't show: somebody may have written it into the text of the dataset's page, or know it and not say so. Only the description file was read, because that's where a program would look.

## What a moved camera does to a trained robot

A [simulation study](https://github.com/binary-core-llc/so101-sim2real-drift) by Binary Core took a robot program that NVIDIA had already trained for the SO-101 (it puts a vial in a rack) and ran it with the camera in two places: where it stood in the simulation, and where the study's real camera stood, 24.2 mm and 1 degree away. Nothing else was different. The share of successful tries fell from 74% to 49.5%, with 200 tries each.

It's one study, one task, and a simulation. It says that a few centimeters can matter, not that they always do.
