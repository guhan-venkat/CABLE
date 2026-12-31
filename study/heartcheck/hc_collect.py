"""Puts every number of the rebuild into one file, results/rebuild.json, from the output files of the runs (nothing typed by hand except the expectations, which are copied from BEFORE.txt and the script headers).      python hc_collect.py"""
import json
from pathlib import Path
O = Path("/data/out/heartcheck"); C = O / "cpu2"
def j(p): return json.loads(Path(p).read_text())
def short(v): return {k: v[k] for k in ("scans", "agreement_mean", "agreement_lowest_scan", "lowest", "mine", "theirs", "largest_person_difference", "size_ratio", "people")}
nb, ucl, nat, anb, anat = j(O / "compare_nb5.json"), j(C / "compare_ucl.json"), j(O / "compare_nat.json"), j(O / "compare_alone_nb.json"), j(O / "compare_alone_nat.json")
def beats(r): v = sorted((x["found"], k) for k, x in r.items()); return dict(scans=len(v), median_found=v[len(v) // 2][0], lowest=v[0], scans_with_saved_time_more_than_100_ms_later=sum(x["shift_ms"] < -100 or x.get("marks_vs_saved", [0, 0, 0])[2] < -100 for x in r.values()), per_scan=r)
out = dict(
    about="Clean-room rebuild of the heart input and the joint linear model from the text of methods.tex. Correlations are means over the seven signals, then scans, then people. In 'people' the first number is the rebuild, the second the project's saved prediction.",
    expected_before=dict(own_beats="more than 98% of the saved beats found within 50 ms in most scans", heart_numbers="r above .95 (rate) and above .8 (spread) with the project's input", heart_alone="within .02 of the project's in every set", five="agreement of the predictions above .97, gain +.02 to +.05, 4 or 5 of 5 people", ucl="agreement above .95, gain +.05 to +.09", pooled="+.063 [.048, .079], 42 of 43, p .00001, equal to the third digit", switches="with the three definitions of the code the predictions become equal", earlier_control="ECG-only model of the older control in the five .20 to .35; old numbers in my estimator alone .30 to .40, gain +.02 to +.035 (this last one was wrong: +.0125)", natview_rebuild="not written down before the run", text_versions="not written down before the run"),
    five_neurobolt_people={k: short(v) for k, v in nb.items()}, ucl={k: short(v) for k, v in ucl.items() if not k.startswith("alone")}, natview_first_member={k: short(v) for k, v in nat.items()},
    heart_alone={**{k: short(v) for k, v in anb.items()}, **{k: short(v) for k, v in ucl.items() if k.startswith("alone")}, **{k: short(v) for k, v in anat.items()}},
    pooled_test_from_the_saved_predictions=j(O / "pooled.json"), pooled_test_from_my_predictions=j(O / "pooled_mine.json"), natview_picks=j(O / "mine_nat_1.json")["folds"],
    definitions_switched_one_at_a_time=dict(five=j(O / "switch_nb5.json"), ucl=j(C / "switch_ucl.json")), text_followed_word_for_word_first_member_five_people=j(C / "text_versions.json"),
    heart_numbers_against_the_projects={**j(O / "inputs_nb.json"), **j(O / "inputs_nat.json"), **j(C / "inputs_ucl_rest.json")}, edges_and_cut_tests=[j(O / "edges_nb.json"), j(C / "edges_ucl_rest.json"), j(O / "edges_nat.json")],
    own_beat_finder=dict(neurobolt=beats(j(O / "beats/nb/report.json")), ucl=beats(j(C / "beats_ucl.json")), ds003768_rest=beats(j(C / "beats_rest.json"))), earlier_use_of_the_heart_in_the_five_people=j(O / "earlier.json"))
(O / "rebuild.json").write_text(json.dumps(out, indent=1, default=float)); print("rebuild.json", (O / "rebuild.json").stat().st_size, "bytes")
for s in ("five_neurobolt_people", "ucl", "natview_first_member", "heart_alone"):
    for k, v in out[s].items(): print(f"{s:24s} {k:32s} mine {v['mine']:.4f} theirs {v['theirs']:.4f} agreement {v['agreement_mean']:.4f} lowest {v['agreement_lowest_scan']:.4f} largest person difference {v['largest_person_difference']:.4f}")
for k, v in out["own_beat_finder"].items(): print(k, {a: b for a, b in v.items() if a != "per_scan"})
