4 Dec 2026: Common sample hides the shoulder behind the plate. Added a fallback torso line from bar to hip in skill v1.1.0.

4 Dec 2026: Skill v1.0.0 required the shoulder to be visible, which would have rejected the common sample. Moved shoulder to optional landmarks.
ffmpeg -i samples/common.mp4 -vf hflip samples/common\_mirrored.mp4
4 Dec 2026: Shoulder visibility 0.998 on common sample although hidden behind the plate. MediaPipe visibility is confidence, not occlusion. Changed torso line to bar to hip whenever a bar is present (v1.2.0).

4 Dec 2026: Assistant said the common sample lifter faces right. CSV shows toe x less than heel x, so the lifter faces left. Made a mirrored copy to test facing direction logic.

4 Dec 2026: Left knee visibility below 0.6 in frames 8 to 12 and 18 to 25 (first descent only). Bottom frames about 0.95, so depth unaffected.
4 Dec 2026: Difficult video: near side 100% visible, shoulder genuinely visible (no plate). Bottom frame overlay ambiguous, both legs drawn; switched to near-side-only drawing in step 2 to check knee placement.
5 Dec 2026: Step 2. Rep counts match manual counts (2 and 3). Near-side-only drawing confirms knee dot on the near knee; earlier ambiguity was the far leg. Common sample femur 257 px and bottoms at frames 64 and 190 agree with hand calculation from the CSV.

5 Dec 2026: Difficult video rep 3 ends before full lockout; agent used the highest hip point after the bottom as lockout. Accepted.


## 7 December 2026

Bar snapping: a rough tap 24 px off (620, 720) snapped to (640.5, 705.5),
within 0.7 px of the known bar end (640, 706). All 236 frames tracked.
Bottom confidence 0.935 and 0.858, unchanged.

Skill version gap: project notes said v1.2.0 was done, but criteria.yaml
was still 1.1.0. The torso line fix (bar to hip whenever a bar is
present) and the visibility note were missing from the file. Without the
fix, back angle on the common sample would have been computed from a
shoulder hidden behind the plate. Re-added and recorded as 1.2.1. No
1.2.0 entry was invented.

Agent claimed it labelled measurements according to point_types. No
point_types section existed; the rule was hardcoded in Python. Moved it
into the yaml (1.2.2) and added an inputs list to every measurement.

Contradiction caught: back angle with the bar came out observed, while
the yaml says the bar to hip line is an estimate of the torso. Added the
torso line as an input so it stays estimated (1.2.3).

Hand checks against pose.csv, all matched the JSON: depth, back angle and
knee position on the difficult video at frames 54, 168 and 295; bar over
midfoot, depth, back angle and knee position on the common video at
frames 64 and 190.

Borderline flag added after seeing verdicts flip on 1 to 2 px. Foot
margin replaced with a measured value: the toe landmark moved 20 px down
at the bottom while the toe stayed on the floor (1.3.0).

## 8 December 2026

Tested my own video (478 x 850, WhatsApp, facing right, bodyweight).
Near side and facing direction detected correctly as right. Hand-checked
depth (minus 0.15 femur lengths) and back angle (29 degrees) against the
annotated frame; both matched.

Limitation found: feet flat on rep 1 read minus 0.19 foot lengths, so the
heel landmark sat 15 px below its standing level, which is impossible.
Foot length in this video is only 79 px, so landmark drift is a larger
share of the foot. The 0.13 foot margin measured on the common sample
does not transfer to low resolution video. Not fixed; recorded.

Bar step changed to ask whether there is a barbell first. Added a
suggested bar point near the shoulder that the user must confirm, so the
app never uses an unconfirmed bar position.

Overlay text was unreadable on a 478 px video. Small videos are now
upscaled to 1080 px wide before drawing.
