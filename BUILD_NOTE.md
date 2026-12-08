# Build note

## Architecture

Video goes through MediaPipe Pose Landmarker to get body landmarks per frame. Reps and bottoms are found from the hip height curve. The bar is tracked with an OpenCV CSRT tracker, started from a point the user gives, with a circle search to snap to the bar end. Measurements are computed from landmarks and the bar. A rules engine reads skill/criteria.yaml and gives a verdict per criterion per rep. An annotation step draws landmarks and verdicts on the video. A Streamlit app wraps this.

The reference document is kept as a separate skill: skill/criteria.yaml and skill/SKILL.md. App code contains no criterion advice text. Changing a threshold means editing the yaml, not the code.

## Models

MediaPipe Pose Landmarker (heavy): pose_landmarker_heavy.task. OpenCV CSRT tracker and Hough circles for the bar. No paid model is called at run time.

## Time

Total build time: about 10 hours across several sessions, 3 hours logged before 5 December and about 7 hours estimated across 5, 7 and 8 December. This is over the 4 to 6 hour time box. Hours before 5 December were logged; later sessions were estimated from file timestamps and chat history.

## Cost

Build cost: free tiers only (Antigravity with Gemini). Per-video cost: nothing, it runs locally. Processing time for the common video, 236 frames: 27 seconds.

## Observed and estimated

Observed means every input was seen by the model: hip, knee, ankle, heel, toe, bar centre. Shoulder is always estimated, because visibility scores were high while the shoulder was hidden behind the plate. Femur length, foot length and both torso lines are estimated. A value counts as observed only if all its inputs are observed.

## Trade-offs

1. Bar over midfoot uses the foot landmarks, which drift. Foot length margin was set to 0.13 from a measured toe drift of 20 px on the common video, not from a guess.
2. The depth check uses a patella offset of 0.08 femur lengths. This is an app assumption.
3. Only the 45 degree back angle target comes from the reference document. Every other threshold is an app assumption marked CALIBRATE in the yaml.
4. The bar is tracked from a user tap, snapped to a circle. Detection constants in bar.py (contrast 15, Canny 100, accumulator 28) are hardcoded.
5. Verdicts use smoothed values. The overlay draws raw landmarks, so they differ by about 0.01.
6. Borderline flags are shown instead of a hard verdict when a value is within a measured margin.

## Limitations

1. C10 to C15 (gaze, knees out, stance, bar placement, flat back, grip and racking) cannot be assessed from a side view and are always reported as cannot assess.
2. Plate parallax can shift the bar position near the frame centre. This was not measured.
3. The foot margin was measured on one video and does not transfer to low resolution video.
4. The suggested bar point was tested on one barbell video. A video with no barbell returns "bar end not found".
5. Deployment was not done. Local launch only.
6. There is no AI explanation layer. Feedback text comes from the skill file.
7. Refusal tests on real front-view clips were not recorded.
8. The C9 threshold flip test was skipped.
9. Per-video foot drift calibration is an idea, not built.
10. Tested on two videos. Results on other camera angles, lighting or lifters are unknown.
