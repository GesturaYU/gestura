# Processing: sessions to labeled amplitude windows (GES-87)

One shared preprocessing step for every recognizer: the threshold reference (GES-88), the
from-scratch model (GES-89) and the pre-trained model (GES-92). All of them are trained and
tested on the same windows. Trace: F3.1; UC11; FR-22, FR-23.

```python
from gestura.processing import Normalizer, WindowConfig, load_windows

windows = load_windows(["<private folder>/sessions"])           # all sessions under the paths
train = windows.of_sessions(train_ids)                           # ids from the split (GES-74)
norm = Normalizer.fit(windows, train_ids)                        # statistics from training only
X_train = norm.transform(train).X                                # (N, R, T, S) float32
X_test = norm.transform(windows.of_sessions(test_ids)).X
norm.save("<private folder>/normalizer.json")                    # same values at run time
```

## Output

`Windows.X` is float32 with shape **(windows, receivers, time steps, subcarriers)** = (N, R, 150,
52) by default. Per window: `session_id`, `trial_id`, `class_label` (names of `trials.csv`) and
`start_ns`. Participant, room and day come from `session.json` through `session_id`. Two
receivers are one more axis (R = 2), not separate windows: both are put on the same sender-id
axis, so they are aligned, and one trial stays one sample. A model that wants a flat input
reshapes R x S itself.

## How a window is built

| Choice | Value | Why |
|---|---|---|
| Packets of a trial | `host_monotonic_ns` inside the cue window (`trials.csv`) | Contract Section 3; the cue times are on the host clock. |
| Order and time axis | Sender `id`, resampled to `rate_hz` (default **50 Hz**) | The reader gives one host time to all lines read in one chunk, and Python 3.12 on Windows steps in 15 ms. The sender's id advances at a steady rate (91 ids/s measured in GES-80), so the id is the finer clock. The id of the window start is the median of `id - rate * (t - start)` over the window's records. |
| Window length and overlap | One window per trial = the first **3 s** (`cue_s`) of the cue window, always 150 steps, no overlap | The recording procedure has one gesture per cue window. The length comes from the settings, not from each trial: the flow ends the cue after a sleep that can wake a few ms late on Windows (3.0001 to 3.0017 s in the GES-80 session), and a measured 3.011 s would give 151 steps and windows that cannot be stacked. A cue more than 50 ms shorter than `cue_s` is left out (`short_cue`). `WindowConfig(length_s, step_s)` gives sliding windows inside the cue window, and `window_at(session, start_ns, end_ns, cfg)` one window of any time span (the replay of GES-102 slides it over the whole session). |
| Missing ids | Linear interpolation on the id axis | Up to the limit below. |
| Subcarriers | The 52 used LLTF subcarriers, fixed: -26..-1, 1..26 | Slots 0 and 27..37 are always zero (contract Section 1). A fixed list keeps the same input size in every session; selecting by the data would not. If `first_word` is 1 the first four bytes are invalid, so subcarrier +1 takes the value of +2 (never seen in the GES-80 session). HT-LTF can be tried later. |
| Feature | Amplitude `sqrt(imag² + real²)` per subcarrier (FR-23) | |
| Per-packet gain (optional) | `per_packet_gain=True`: each packet divided by its mean over the 52 subcarriers, before resampling. Default off. | In the GES-80 check session the level of all subcarriers together changes by a median 8.8 % from one packet to the next, also without a gesture, although the receiver gain is fixed after 100 packets. The step removes it: the variation inside a window fell from 0.101 to 0.065. It also removes a change that a gesture makes on all subcarriers together: in the same session the small difference between gesture and no-gesture windows (0.111 against 0.101) was gone (0.065 against 0.065). That session is one check, not dataset; compare both settings on the validation split of the first dataset sessions before a model keeps it. |
| Normalization, step 1 | `relative=True`: each subcarrier divided by its mean over the window | Removes the fixed gain of the room, the distance and the board, which matters for the held-out room split. It uses only the window itself, so nothing leaks between sessions. |
| Normalization, step 2 | `Normalizer`: z-score per receiver and subcarrier, mean and standard deviation over all time steps of the **training sessions only** | docs/evaluation-splits-v1.md, Section 3. `fit` takes the training session ids and refuses an empty list; the ids used are saved with the statistics. |

## Which form each recognizer takes

All three recognizers (threshold reference GES-88, from-scratch model GES-89, pre-trained model
GES-92) take the windows of `load_windows(paths, cfg)` with the same `WindowConfig`, so that
they are compared on the same input:

- **Per-packet gain only here.** The recognizers had their own per-packet step; it is switched
  off in them (GES-88/89/92), and `per_packet_gain` decides it for all three. The on/off
  comparison on the validation split of the first dataset sessions therefore covers all models.
- **The windows stay positive** (around 1 with `relative`), as the recognizers check.
- **`Normalizer` is optional.** A model that normalizes each window itself does not need it: the
  per-window z-score of GES-89 cancels it exactly. A model without its own normalization fits it
  on the training sessions only and saves it for evaluation and the real-time service.

Each window set keeps its settings in `Windows.config`. `Normalizer` saves them with the
statistics and refuses windows whose values or size differ (rate, number of steps, per-packet
gain, relative), and windows or statistics without settings. Where the windows start does not
matter, so sliding 3 s windows of the real-time service fit statistics from whole trials.

## Windows left out

Each left-out window is listed in `Windows.skipped` with its session, trial and reason:

| Reason | When |
|---|---|
| `failed_trial` | The recorder marked the trial failed (`failed=true`). |
| `no_packets` | A receiver has no packet in the window. |
| `missing_ids` | Fewer than 80 % of the expected sender ids (`max_missing_fraction` 0.2; expected = id rate x window length). |
| `warm_up` | The window holds one of the first 100 records of the stream, or after a `receiver_restarted` or `receiver_reconnected` event (gain warm-up, contract Section 1). |
| `sender_restart` | The sender ids go back inside the window. |
| `short_cue` | The cue window is more than 50 ms shorter than `cue_s`. |

## Command line

From the repository root, with `src` on the Python path:

```
python -m gestura.processing "<private folder>\Gestura CSI Recordings"
python -m gestura.processing "<private folder>\Gestura CSI Recordings" --out "<private folder>\windows.npz"
python -m gestura.processing "<private folder>\Gestura CSI Recordings" --per-packet-gain
```

It prints the windows per class and the left-out windows per session. `--out` saves X, the
labels (not normalized) and the window settings; it is refused inside the repository, because
windows of real sessions are participant data.

## Synthetic sessions for tests and model code

`gestura.processing.synthetic.make_synthetic_session(folder, ...)` writes a small session in
the contract layout that passes the session validator. During a gesture the amplitude is
modulated per class: push is one short movement (a 0.8 s bump), slow wave 1.5 Hz and fast wave
3 Hz over the window, no gesture none; each subcarrier has its own phase. Options add failed
trials, packet loss, a receiver reconnect and a per-packet level change (`gain_jitter`).

Use it to run code end to end, not to measure a recognizer: the classes are far easier to tell
apart than real gestures, so an accuracy on synthetic sessions says nothing about the system.
Test data only.

The synthetic writer uses the collection tool's session writer (`app.collection.session_files`),
so its files follow the contract exactly. It is a test helper: `windows.py` and `normalize.py`
import nothing from `app`. Moving the session file writer from `app` into `dataset` would remove
this dependency for `dataset/validate.py` as well; that is a separate change, after the open
collection pull requests are merged.

## Checked

- `tests/processing/test_windows.py`: window count, labels and shape; windows hold their own
  trial's signal; left-out windows; cue windows a few ms long or short; sliding windows; per-packet
  gain; push as one short movement;
  normalization from training sessions only, and refused for windows with other settings; the
  fixed subcarrier list.
- GES-80 hardware session (Windows, one receiver, kept outside the repository): 50 trials gave 50
  windows of (1, 150, 52), none left out. In the fault-test session the failed trial was left
  out. The resampled id axis stayed inside each window's ids except for at most 2 of 150 steps at
  the edges.
