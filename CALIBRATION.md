# Calibration notes

Skill version 1.3.0. Only the 45 degree back angle target comes from the
reference document. Every other threshold is an app assumption.

## Measured
Foot landmark drift: on the common sample the toe landmark moved down
about 20 px at the bottom (frame 0 y 1816.65, frame 56 y 1836.71) while
the toe stayed on the floor. Borderline margin for foot lengths set to
0.13 from this.

## Findings that depend on assumptions
Depth, common rep 2: the hip joint is 3 px above the knee joint. It meets
only because of the 0.08 femur length patella offset, which is an app
assumption. Without it, rep 2 fails.

Feet flat, common: heel rise of 0.09 foot lengths is inside landmark
drift. Flagged borderline. I would not tell a lifter their heels rise
on this evidence.

Knees forward, common rep 1: fails by 2 px. Flagged borderline.

## Findings that hold
Bar over midfoot and bar path, common: the bar finishes 90 px ahead of
midfoot at the bottom (0.58 foot lengths), and drifts 80 px across the
rep. Both are well beyond landmark drift. Hand-checked against pose.csv
at frame 64. Limitation: the plate is closer to the camera than the foot,
so some parallax; at the bottom the bar is near frame centre, so the
effect should be small. Not measured.
