# Trophallaxis tables

An event is at least 50 consecutive trophallaxis frames within one candidate contact of one pair. A frame is trophallaxis if the classifier detects it in the clip of either bee, and each event is counted once per pair. Times are in seconds at 50 fps, and `group` is the treatment.

**`trophallaxis_events.csv`**, one row per event

| Column | Meaning |
| --- | --- |
| `sequence` | Trial |
| `bee1`, `bee2` | The pair, as the N of TRex's `fish_N`, lower number first |
| `interaction_id` | Number of the candidate contact within the pair |
| `start_frame`, `end_frame` | First and last frame of the event |
| `duration_frames`, `start_s`, `duration_s` | Duration and start time |
| `mean_prob` | Mean over the event of the higher of the two clips' probabilities |
| `bee1_scent`, `bee2_scent` | Scent role, such as `scented_1` |
| `bee1_scented`, `bee2_scented` | Whether the bee was scented |
| `pair_type` | `scented-scented`, `mixed` or `unscented-unscented` |

**`trophallaxis_per_pair.csv`**, one row per pair with a candidate contact, also when it had no event: number of events, total, mean and longest duration, number of candidate contacts (`n_interaction_segments`), candidate time (`frames_evaluated`, `seconds_evaluated`) and the share of candidate time that is trophallaxis (`frac_time_trophallaxis`).

**`trophallaxis_per_bee.csv`**, one row per bee. An event counts for both partners. Without scent roles, a bee with no candidate contact is absent.

**`trophallaxis_per_sequence.csv`**, one row per trial, also with no event: recording resolution, number of events, total and mean duration.

The scent columns are blank where the treatment table has no usable row for the trial. That table has the columns `video_name`, `scented_1`, `scented_2`, `unscented_1` and `unscented_2`, each naming a `fish_N`. `SOURCE.json` records the runs and inputs of the export.
