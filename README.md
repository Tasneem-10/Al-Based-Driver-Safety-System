# Smart Driver Eyes

[الدليل بالعربي](README_AR.md) · Python 3.11–3.12 · Windows · Webcam

A webcam demo that classifies eyes as open or closed and sounds an alarm after **2.5 seconds of continuous predicted closure**. A separate warning signals four seconds without a usable face measurement.

**Use this project at a desk only.** It measures eye closure. It cannot establish whether someone is asleep or fit to drive.

## First run

1. Extract the entire project. On Windows, install Python 3.11 or 3.12 with the Python launcher, then double-click `START.bat`. The first run creates a local environment and installs the packages in `requirements.txt`.
2. If you already have a compatible environment, run `START_REUSE.bat` instead. Select your trusted project folder containing `.venv` or select `.venv` directly. This runs the new app with that interpreter without copying or installing packages.
3. Check your speaker volume and camera permissions. Use **Collect Data** and enter `P01` or `P02`. Use the same code for each returning participant.
4. **Two high beeps** mean open your eyes. **One low beep** means close them. Open again at the next double beep. If the sound check fails, cancel and fix the audio first.
5. After five rounds, choose **New** and click **Results** to train and evaluate. Click **Start Monitoring** to train on the selected dataset and see the winning model in the dashboard. Stop monitoring before switching datasets.

The public source package excludes personal recordings and session files. One completed session is enough to run the demo. **Original** reads local baseline files from `team_data/`. **New** reads fresh sessions from `new_data/`. The app keeps the two datasets separate.

## How a frame becomes an alert

1. OpenCV reads a frame. MediaPipe Face Mesh locates six landmarks per eye.
2. For each eye, the eye aspect ratio (EAR) is the sum of two vertical eyelid distances divided by twice the horizontal eye width. The mean EAR of both eyes is the single input feature.
3. The selected classifier predicts one label per usable frame. A timer filters brief blinks. Losing face tracking resets the eye timer.
4. The app logs the alert time and type in `alert_history.csv`. Car mode changes only the displayed background.

## Evaluation

Each round contains 12 open and 12 closed measurements. Recording begins one second after each cue, with at least 100 ms between samples. Labels come from the instructions. Tracking loss or less than 0.025 separation between the two round means triggers a retry. This quality check may exclude difficult cases.

The original experiment used **240 observations from two participants**. Rounds 1–3 trained the models (144), round 4 selected the winner (48), and round 5 tested that winner (48). Participant ID and round number are excluded from the predictors.

| Validation model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Decision tree, depth 1, entropy | 89.6% | 100% | 79.2% | **88.4%** |
| 5-nearest neighbors | 87.5% | 100% | 75.0% | 85.7% |
| Logistic regression with standardization | 81.2% | 100% | 62.5% | 76.9% |

Selection uses validation F1, followed by recall and then the table order. Scaling is fitted on training data only. The selected tree classified **42 of 48** test observations correctly.

| Actual state | Predicted open | Predicted closed |
| --- | ---: | ---: |
| Open | 20 | 4 |
| Closed | 2 | 22 |

With closed eyes as the positive class, test accuracy was **87.5%**, precision **84.6%**, recall **91.7%**, and F1 **88.0%**. These are baseline frame-level results collected before the revised audio cues. Both people appear in all splits. Nearby observations are correlated. The experiment does not measure performance on unseen people or the accuracy of timed alarms.

## Code map

| Module | Responsibility |
| --- | --- |
| `app.py` | Camera, sound, live inference, timers and event logging |
| `vision.py` | Landmark distances and EAR |
| `collection.py` | Cue timing, sample spacing and round validation |
| `learning.py` | Session loading, deduplication, splits, training and evaluation |
| `dashboard.py` | Tkinter controls, overlay and optional car background |

Each session CSV has columns `Member,Round,EAR,Closed`, with 0 for open and 1 for closed. To evaluate local sessions without a camera, run `python learning.py` in the configured environment. Generated reports in `results/` are refreshed on evaluation. Models live in memory. Raw camera frames are not saved.

## Sharing

Keep session files, local logs, results and virtual environments private. The included `.gitignore` excludes these from new Git commits. Check staged files before publishing and confirm you can redistribute the supplied background image and alarm recording.
