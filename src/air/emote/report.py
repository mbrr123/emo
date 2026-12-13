"""Render ``eval/emote_report.json`` as ``eval/emote_report.md``.

    python -m air.emote.report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NAMES = {
    "egemaps": "eGeMAPS only",
    "egemaps+bz": "eGeMAPS + baseline z (fallback, shipped)",
    "w2v2": "wav2vec2 only",
    "w2v2+egemaps+bz": "wav2vec2 + eGeMAPS + baseline z",
    "w2v2+egemaps+bz+w2v2delta": "wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped)",
}


def _f(x: float | None, nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(r: dict, k: str) -> str:
    lo, hi = r[k]
    return f"{r[k.replace('_ci95', '')]:.3f} ({lo:.2f}–{hi:.2f})"


def render(rep: dict) -> str:
    """Markdown for ``eval/emote_report.md`` from the JSON report."""
    sp = rep["split"]
    out = ["# EMOTE evaluation", "",
           "**Data provenance.** Every number below is on acted speech (CREMA-D, RAVDESS) and, in the streaming "
           "section, on stitched acted clips. Acted and synthetic data are test evidence only and are not "
           "real-world validation; stitched calls are a stress test, not ground truth for state transitions. "
           "Domain accuracy on real collection calls is unmeasured.", ""]
    out += [
        (f"CREMA-D split by actor: {sp['train_speakers']} train, {sp['calib_speakers']} calibration, "
        f"{sp['test_speakers']} test. RAVDESS (24 actors) is never trained on. "
        "95% intervals are speaker-level bootstraps. Clips the front end's VAD hears as silence are "
        "excluded from the clip-level metrics and reported as VAD misses."),
        "",
    ]
    if rep.get("mosei_train"):
        out += [("**CMU-MOSEI.** The heads are also trained on CMU-MOSEI (YouTube monologues: natural, varied "
                 "microphones and rooms; one speaker per video; emotion intensities rated by annotators who also saw "
                 "the video; transcripts never read). Videos are split ~65/15/20 into train / calibration / "
                 "`mosei_test` (development data, speaker-independent). MELD is not trained on, so `meld_test` "
                 "is an unseen natural-speech corpus here."), ""]
    if rep.get("meld_train"):
        out += [("**MELD.** The heads are also trained on MELD's train split (Friends TV dialogue: natural, "
                 "noisy, unscripted delivery; labels only, the transcript column is never read), with 15% of its "
                 "dialogues used for calibration. MELD test is development data; MELD dev is locked. The six main "
                 "cast members speak in every MELD split, so `meld_test` is not speaker-independent: "
                 "`meld_test_noncast` (guest speakers only) is the honest cross-speaker number."), ""]
    out += [

        "## Distress and state, clip level",
        "",
        "| Model | Corpus | Distress AUROC | Quiet-distress AUROC | Agitated AUROC | State macro-F1 | Brier | ECE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, by in rep["variants"].items():
        for corpus, r in by.items():
            out.append(
                f"| {NAMES.get(name, name)} | {corpus} | {_ci(r, 'distress_auroc_ci95')} | "
                f"{_ci(r, 'quiet_distress_auroc_ci95')} | {r['agitated_auroc']:.3f} | "
                f"{r['state_macro_f1']:.3f} | {r['distress_brier']:.3f} | {r['distress_ece']:.3f} |")
    prim = rep["variants"]["w2v2+egemaps+bz+w2v2delta"]
    out += ["", "## Operating points (primary model)", "",
            ("| Corpus | Threshold | Distress recall | False alarm | Quiet-distress recall | "
            "Quiet-distress recall incl. VAD misses | Agitated recall |"),
            "|---|---|---|---|---|---|---|"]
    for corpus, r in prim.items():
        for t in ("0.5", "0.7"):
            out.append(
                f"| {corpus} | {t} | {r[f'distress_recall@{t}']:.2f} | {r[f'distress_false_alarm@{t}']:.2f} | "
                f"{r[f'quiet_distress_recall@{t}']:.2f} | {r[f'quiet_distress_recall_e2e@{t}']:.2f} | "
                f"{r[f'agitated_recall@{t}']:.2f} |")
    c = prim["crema_test"]
    out += ["", ("VAD misses on CREMA-D test (share of clips with no speech detected): "
            f"calm {c['vad_miss_rate_calm']:.1%}, agitated {c['vad_miss_rate_agitated']:.1%}, "
            f"subdued distress {c['vad_miss_rate_subdued_distress']:.1%}."), ""]
    out += ["## Confidence (primary model)", "",
            "| Corpus | Confidence ECE | Coverage at confidence ≥ 0.4 | State accuracy, all | State accuracy, confident |",
            "|---|---|---|---|---|"]
    for corpus, r in prim.items():
        out.append(f"| {corpus} | {r['confidence_ece']:.3f} | {r['coverage@conf0.4']:.2f} | "
                   f"{r['state_acc_all']:.3f} | {_f(r['state_acc@conf0.4'], 3)} |")
    raw, resc = rep["pretrained_w2v2_raw"], rep.get("w2v2_rescaled_to_proxy_not_shipped")
    out += ["", "## Arousal and valence (CCC)", "",
            ("Targets are circumplex coordinates of the acted category (a proxy: neither corpus has "
            "rated dimensions). All clips, VAD misses included."), "",
            "| Output | CREMA-D test arousal | CREMA-D test valence | RAVDESS arousal | RAVDESS valence |",
            "|---|---|---|---|---|",
            (f"| Pretrained wav2vec2, rescaled to −1..1 (shipped) | {raw['crema_test']['ccc_arousal']:.2f} | "
            f"{raw['crema_test']['ccc_valence']:.2f} | {raw['ravdess']['ccc_arousal']:.2f} | "
            f"{raw['ravdess']['ccc_valence']:.2f} |")]
    if resc:
        out.append(f"| Linear rescale fitted on CREMA-D train (not shipped) | {resc['crema_test']['ccc_arousal']:.2f} | "
                   f"{resc['crema_test']['ccc_valence']:.2f} | {resc['ravdess']['ccc_arousal']:.2f} | "
                   f"{resc['ravdess']['ccc_valence']:.2f} |")
    eg = rep["variants"]["egemaps+bz"]
    out.append(f"| eGeMAPS LightGBM regressors (fallback) | {eg['crema_test']['ccc_arousal']:.2f} | "
               f"{eg['crema_test']['ccc_valence']:.2f} | {eg['ravdess']['ccc_arousal']:.2f} | "
               f"{eg['ravdess']['ccc_valence']:.2f} |")
    zs = rep.get("pretrained_zero_shot")
    if zs:
        out += ["", "## Pretrained model benchmark (kept, domain accuracy unproven)", "",
                ("How much comes from the pretrained wav2vec2 alone. `-valence` and `arousal` use the network's "
                 "raw output as the distress score with no fitting; `A/D/V logistic` is a 3-weight logistic "
                 "regression on its outputs (CREMA-D train). Compare with the trained heads above. All acted "
                 "speech: how it transfers to real phone calls is not measured yet."), "",
                "| Score | CREMA-D test distress AUROC | CREMA-D quiet-distress AUROC | RAVDESS distress AUROC | RAVDESS quiet-distress AUROC |",
                "|---|---|---|---|---|"]
        label = {"neg_valence": "Pretrained −valence (zero-shot)", "arousal": "Pretrained arousal (zero-shot)",
                 "adv_logistic": "Pretrained A/D/V + logistic"}
        for k, lab in label.items():
            c_, r_ = zs["crema_test"][k], zs["ravdess"][k]
            out.append(f"| {lab} | {c_['distress_auroc']:.3f} | {c_['quiet_distress_auroc']:.3f} | "
                       f"{r_['distress_auroc']:.3f} | {r_['quiet_distress_auroc']:.3f} |")
        v = rep["variants"]["w2v2+egemaps+bz+w2v2delta"]
        c_, r_ = v["crema_test"], v["ravdess"]
        out.append(f"| Shipped heads (wav2vec2 + eGeMAPS + baseline) | {c_['distress_auroc']:.3f} | "
                   f"{c_['quiet_distress_auroc']:.3f} | {r_['distress_auroc']:.3f} | {r_['quiet_distress_auroc']:.3f} |")
    if "detail_macro_f1" in prim["crema_test"]:
        out += ["", "## Richer internal estimates (detailed states)", "",
                ("Behind the four public states EMOTE keeps a five-way estimate (calm, stressed, angry, "
                 "distressed, resigned) in `EmoteState.detail`. It is for display and audit; the safety "
                 "controller never reads it. Evasive and cooperative are not estimated: the voice alone cannot "
                 "establish them. Labels are acted proxies (see `air/emote/labels.py`)."), "",
                "| Corpus | Macro-F1 | Balanced acc. | Recall calm | stressed | angry | distressed | resigned | Nests in coarse state |",
                "|---|---|---|---|---|---|---|---|---|"]
        for corpus, r in prim.items():
            rc = r["detail_recall"]
            out.append(f"| {corpus} | {r['detail_macro_f1']:.3f} | {r['detail_balanced_acc']:.3f} | "
                       + " | ".join(_f(rc[k], 2) for k in ("calm", "stressed", "angry", "distressed", "resigned"))
                       + f" | {r['detail_nests_in_state']:.1%} |")
    sc = rep.get("stitched_calls")
    if sc:
        out += ["", "## Streaming: stitched calls through the live path", "",
                (f"{sc['n_calls']} calls from CREMA-D test actors, each four neutral clips then up to "
                f"{sc['blocks_per_call']} three-clip blocks of one state. FrontEnd → EmoteTracker every "
                "second, with the live adaptive baseline. Scored on ticks whose whole 5 s window is "
                f"inside one block, after the baseline is ready. CPU: {sc['cpu']} cores (cloud container)."), "",
                ("| Backend | Distress AUROC / tick | Quiet-distress AUROC | Agitated AUROC | Uncertain share | "
                "Front end p95 ms | EMOTE p95 ms | Total p50 ms | Total p95 ms | Max ms |"),
                "|---|---|---|---|---|---|---|---|---|---|"]
        for name in ("w2v2", "egemaps"):
            r = sc[name]
            lat = r["latency_ms"]
            out.append(
                f"| {name} | {r['distress_auroc_per_tick']:.3f} | {r['quiet_distress_auroc_per_tick']:.3f} | "
                f"{r['agitated_auroc_per_tick']:.3f} | {r['uncertain_share']:.2f} | {lat['frontend_p95']:.0f} | "
                f"{lat['emote_p95']:.0f} | {lat['total_p50']:.0f} | {lat['total_p95']:.0f} | {lat['total_max']:.0f} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    """CLI: render the EMOTE report."""
    src = Path(argv[0] if argv else (sys.argv[1] if len(sys.argv) > 1 else "eval/emote_report.json"))
    md = src.with_suffix(".md")
    md.write_text(render(json.loads(src.read_text())))
    print(md)


if __name__ == "__main__":
    main()
