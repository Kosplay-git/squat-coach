4 Dec 2026: Common sample hides the shoulder behind the plate. Added a fallback torso line from bar to hip in skill v1.1.0.

4 Dec 2026: Skill v1.0.0 required the shoulder to be visible, which would have rejected the common sample. Moved shoulder to optional landmarks.
ffmpeg -i samples/common.mp4 -vf hflip samples/common\_mirrored.mp4
4 Dec 2026: Shoulder visibility 0.998 on common sample although hidden behind the plate. MediaPipe visibility is confidence, not occlusion. Changed torso line to bar to hip whenever a bar is present (v1.2.0).

4 Dec 2026: Assistant said the common sample lifter faces right. CSV shows toe x less than heel x, so the lifter faces left. Made a mirrored copy to test facing direction logic.

4 Dec 2026: Left knee visibility below 0.6 in frames 8 to 12 and 18 to 25 (first descent only). Bottom frames about 0.95, so depth unaffected.
4 Dec 2026: Difficult video: near side 100% visible, shoulder genuinely visible (no plate). Bottom frame overlay ambiguous, both legs drawn; switched to near-side-only drawing in step 2 to check knee placement.
5 Dec 2026: Step 2. Rep counts match manual counts (2 and 3). Near-side-only drawing confirms knee dot on the near knee; earlier ambiguity was the far leg. Common sample femur 257 px and bottoms at frames 64 and 190 agree with hand calculation from the CSV.

5 Dec 2026: Difficult video rep 3 ends before full lockout; agent used the highest hip point after the bottom as lockout. Accepted.

