"""Write the event tables, described in TABLES.md, to outputs/03_export."""
import json
import shutil

import pandas as pd

from troph.events import CONTACT, either_view, find_events
from troph.pipeline import RECORD, predictions
from troph.settings import FPS, LOW_RESOLUTION, ROOT, load_paths

ROLES = ("scented_1", "scented_2", "unscented_1", "unscented_2")


def load_scent(path):
    """``{(sequence, bee): role}`` from the treatment table, and the trials with unusable rows."""
    scent, rejected = {}, []
    for row in pd.read_csv(path).itertuples():
        bees = {str(getattr(row, role)).strip(): role for role in ROLES}
        if len(bees) == len(ROLES) and all(bee.removeprefix("fish_").isdigit() for bee in bees):
            scent.update({(row.video_name, int(bee.removeprefix("fish_"))): role for bee, role in bees.items()})
        else:
            rejected.append(row.video_name)
    return scent, rejected


def is_scented(role):
    return role.startswith("scented") if role else None


def pair_type(role1, role2):
    if not (role1 and role2):
        return ""
    return {2: "scented-scented", 1: "mixed", 0: "unscented-unscented"}[is_scented(role1) + is_scented(role2)]


def duration_stats(events):
    seconds = events["duration_s"]
    return {
        "n_events": len(events),
        "total_s": round(float(seconds.sum()), 2),
        "mean_event_s": round(float(seconds.mean()), 2) if len(events) else 0.0,
        "max_event_s": round(float(seconds.max()), 2) if len(events) else 0.0,
    }


def export_tables(predictions, scent):
    """The four tables of TABLES.md, from ``(group, sequence, table)`` predictions."""
    events, contacts, bees, trials = [], [], set(), []
    for group, sequence, table in predictions:
        trials.append((group, sequence))
        bees |= {(group, sequence, int(bee)) for bee in {*table["id1"], *table["id2"]}}
        bees |= {(group, sequence, bee) for trial, bee in scent if trial == sequence}
        for (bee1, bee2, contact), part in either_view(table).groupby(CONTACT, sort=False):
            part = part.sort_values("frame")
            frames, probability = part["frame"].to_numpy(), part["prob_1"].to_numpy()
            trial = {"group": group, "sequence": sequence, "bee1": int(bee1), "bee2": int(bee2)}
            contacts.append({**trial, "frames": len(part)})
            role1, role2 = scent.get((sequence, bee1), ""), scent.get((sequence, bee2), "")
            for start, length in find_events(part["predicted_label"]):
                events.append({
                    **trial, "interaction_id": contact,
                    "start_frame": int(frames[start]), "end_frame": int(frames[start + length - 1]),
                    "duration_frames": length,
                    "start_s": round(float(frames[start]) / FPS, 2), "duration_s": round(length / FPS, 2),
                    "mean_prob": round(float(probability[start : start + length].mean()), 4),
                    "bee1_scent": role1, "bee2_scent": role2,
                    "bee1_scented": is_scented(role1), "bee2_scented": is_scented(role2),
                    "pair_type": pair_type(role1, role2),
                })
    events = pd.DataFrame(events).sort_values(["group", "sequence", "bee1", "bee2", "start_frame"])
    contacts = pd.DataFrame(contacts)

    per_pair = []
    for (group, sequence, bee1, bee2), part in contacts.groupby(["group", "sequence", "bee1", "bee2"]):
        mine = events[(events["sequence"] == sequence) & (events["bee1"] == bee1) & (events["bee2"] == bee2)]
        role1, role2 = scent.get((sequence, bee1), ""), scent.get((sequence, bee2), "")
        frames = int(part["frames"].sum())
        per_pair.append({
            "group": group, "sequence": sequence, "bee1": bee1, "bee2": bee2,
            "bee1_scent": role1, "bee2_scent": role2, "pair_type": pair_type(role1, role2),
            **duration_stats(mine),
            "n_interaction_segments": len(part),
            "frames_evaluated": frames, "seconds_evaluated": round(frames / FPS, 2),
            "frac_time_trophallaxis": round(float(mine["duration_frames"].sum()) / frames, 4),
        })

    per_bee = []
    for group, sequence, bee in sorted(bees):
        here = events[events["sequence"] == sequence]
        mine = here[(here["bee1"] == bee) | (here["bee2"] == bee)]
        partners = [*here.loc[here["bee1"] == bee, "bee2"], *here.loc[here["bee2"] == bee, "bee1"]]
        partner_scented = [is_scented(scent.get((sequence, partner), "")) for partner in partners]
        role = scent.get((sequence, bee), "")
        in_contact = (contacts["sequence"] == sequence) & ((contacts["bee1"] == bee) | (contacts["bee2"] == bee))
        per_bee.append({
            "group": group, "sequence": sequence, "bee_id": bee, "trex_name": f"fish_{bee}",
            "scent": role, "scented": is_scented(role),
            **duration_stats(mine),
            "n_partners": len(set(partners)), "n_interaction_segments": int(in_contact.sum()),
            "n_events_scented_partner": partner_scented.count(True),
            "n_events_unscented_partner": partner_scented.count(False),
        })

    per_sequence = []
    for group, sequence in sorted(trials):
        seconds = events.loc[events["sequence"] == sequence, "duration_s"]
        per_sequence.append({
            "group": group, "sequence": sequence,
            "resolution": "1280x720" if sequence in LOW_RESOLUTION else "1920x1080",
            "event_count": len(seconds), "total_seconds": round(float(seconds.sum()), 2),
            "mean_event_sec": round(float(seconds.mean()), 4) if len(seconds) else 0.0,
        })
    return {"events": events, "per_pair": pd.DataFrame(per_pair), "per_bee": pd.DataFrame(per_bee),
            "per_sequence": pd.DataFrame(per_sequence)}


def main():
    paths = load_paths()
    scent, rejected = load_scent(paths.treatment) if paths.treatment else ({}, [])
    if rejected:
        print("treatment rows skipped, incomplete roles:", rejected)
    tables = export_tables(predictions(paths), scent)
    out = paths.outputs / "03_export"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"trophallaxis_{name}.csv", index=False)
        print(f"{name}: {len(table)} rows")
    record = json.loads((paths.outputs / RECORD).read_text())
    (out / "SOURCE.json").write_text(json.dumps({
        "weights_sha256": record["weights_sha256"],
        "predictions": {name: found["steps"]["feral"] for name, found in record["passes"].items()},
        "treatment": paths.treatment.name if paths.treatment else None,
    }, indent=2) + "\n")
    shutil.copyfile(ROOT / "TABLES.md", out / "README.md")
    print("tables:", out)


if __name__ == "__main__":
    main()
