# Squat Coach

Upload a side-view barbell squat video. The app finds reps, tracks hips, knees, ankles, torso and bar, and checks each rep against 15 criteria from a reference document. Each finding says whether it was observed or estimated. Criteria a side view cannot assess are reported as "cannot assess".

## Setup (Windows)

1. Install Python 3.12, ffmpeg and git.
2. In the project folder: python -m venv .venv
3. .venv\Scripts\activate
4. pip install -r requirements.txt
5. Download the MediaPipe Pose Landmarker heavy model and save it in the models folder.
   Model: pose_landmarker_heavy.task
   Source: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
6. No environment variables are needed. No API keys are used.

## Launch

.venv\Scripts\activate
streamlit run app.py

## Command line

python scripts/assess.py samples/common.mp4 --bar 620 720 --bar-position not_sure
python scripts/assess.py samples/difficult.mp4
python scripts/annotate.py samples/common.mp4

The sample videos are not in this repository. Put your own side-view videos in the samples folder.

## Where things are

skill/criteria.yaml: the 15 criteria, thresholds and feedback text.
skill/SKILL.md: what the reference document says and what a side view can and cannot assess.
pipeline/: pose, reps, bar tracking, measurements, rules, annotation.
evidence/: results on the common sample and one difficult video.
BUILD_NOTE.md: architecture, models, time, cost, trade-offs, limitations.
AI_USE.md: what was delegated to AI, what was checked, one mistake caught.
