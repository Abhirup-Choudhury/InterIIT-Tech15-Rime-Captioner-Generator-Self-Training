"""One page per audio: player, ground truth, raw (captioner) result, rubric score, confidence table, 3 targeted descriptions."""
import base64, glob, html, json
from pathlib import Path

CSS = """<style>
.c{font-family:system-ui,sans-serif;max-width:1050px;margin:18px auto;padding:14px 18px;border:1px solid #bbb;border-radius:10px;background:#fff;color:#111}
.c h2{margin:.1em 0}.c h3{margin:1em 0 .3em}.c table{border-collapse:collapse;width:100%;font-size:13px}
.c td,.c th{border:1px solid #ccc;padding:3px 6px;text-align:left;vertical-align:top}.c th{background:#f1f1f1;color:#111}
.ok{background:#d9f2d9;color:#111}.bad{background:#f8d4d4;color:#111}.mid{background:#fdf0c4;color:#111}.pill{display:inline-block;padding:2px 9px;border-radius:12px;background:#e8e8ff;color:#111;margin:2px 6px 2px 0;font-size:13px}
.box{background:#f6f6f6;color:#111;padding:8px 10px;border-radius:6px;white-space:pre-wrap;font-size:13px}pre.box{font-family:monospace;overflow-x:auto}
</style>"""
E = html.escape


def clip_html(res, wav_path=None):
    h = [f"<div class='c'><h2>{E(res['clip_id'])}</h2>"]
    h.append(f"<span class='pill'>{E(str(res['language']))}</span><span class='pill'>{res['duration_s']:.1f} s</span><span class='pill'>{E(str(res.get('gender')))}</span><span class='pill'>{E(str(res.get('age_group')))}</span><span class='pill'>{E(str(res.get('scenario')))}</span>")
    if wav_path and Path(wav_path).exists():
        b = base64.b64encode(Path(wav_path).read_bytes()).decode()
        h.append(f"<p><audio controls src='data:audio/wav;base64,{b}'></audio></p>")
    h.append(f"<p><b>Transcript</b> (what is said): {E(str(res.get('transcript')))}</p>")
    rr = res["raw_rubric"]; runs = ", ".join("%.2f" % r["score"] for r in res["run_rubric"])
    h.append("<h3>1. Raw result of the captioner (5 runs, consensus) vs the golden ground truth</h3>")
    h.append(f"<p><span class='pill'>Rubric score (consensus) <b>{rr['score']:.3f}</b></span><span class='pill'>mean of runs <b>{res['run_score_mean']:.3f}</b></span>"
             f"<span class='pill'>each run: {runs}</span><span class='pill'>overall confidence <b>{res['overall_confidence']:.3f}</b></span>"
             f"<span class='pill'>by axis: " + ", ".join(f"{k} {v:.2f}" for k, v in rr["by_axis"].items()) + f"</span><span class='pill'>{rr['stated']}/{rr['n']} items stated</span></p>")
    h.append("<p><b>Ground-truth description</b></p><div class='box'>" + E(str(res.get("gt_description"))) + "</div>")
    h.append(f"<p><b>Captioner raw description</b> (most typical of the runs, {res['raw']['words']} words)</p><div class='box'>" + E(res["raw"]["description"]) + "</div>")
    h.append("<h3>2. Confidence score per field</h3><table><tr><th>field</th><th>item / axis</th><th>weight</th><th>ground truth (golden)</th><th>stability s</th><th>judge trust t</th><th>confidence s×t</th><th>right in runs</th><th>main failure</th><th>writing strategy</th><th>consensus status</th></tr>")
    cs = {r["i"]: r["status"] for r in res["raw_records"]}
    for f in sorted(res["fields"], key=lambda f: -f["priority"]):
        h.append(f"<tr class='{'bad' if f['weak'] else 'ok'}'><td>{E(f['id'])}</td><td>{f['item']} / {f['axis']}</td><td>{f['w']}</td><td>{E(f['gt'])}</td>"
                 f"<td>{f['stability']:.2f}</td><td>{f['trust']:.2f}</td><td><b>{f['confidence']:.2f}</b></td><td>{f['accuracy']:.0%}</td><td>{E(str(f['main_failure']))}</td><td>{f['strategy']}</td><td>{cs.get(f['i'])}</td></tr>")
    h.append("</table><p>Red rows are weak fields: they get explicit, detailed treatment in the targeted descriptions. Green rows are strong: kept as the captioner said them.</p>")
    h.append("<h3>3. Targeted descriptions (new training data, 3 per audio)</h3>")
    for t in res.get("targeted", []):
        h.append(f"<h4>Variant {t['variant']}</h4><p><span class='pill'>{t['words']} words</span><span class='pill'>prose by {E(t['prose_by'])}</span><span class='pill'>weak first: {E(', '.join(dict.fromkeys(t['weak_first'])))}</span></p>")
        h.append("<p><b>Short form for Indic Parler-TTS</b></p><div class='box'>" + E(t["short_description"]) + "</div>")
        if t["not_steerable_in_short_form"]: h.append("<p><i>Weak fields Parler cannot be steered on (only in the long form):</i> " + E(", ".join(t["not_steerable_in_short_form"])) + "</p>")
        h.append("<p><b>Full description (up to 300 words)</b></p><div class='box'>" + E(t["description"]) + "</div>")
        h.append("<p><b>Dataset-format JSON</b></p><pre class='box'>" + E(json.dumps({"clip_id": res["clip_id"], "description": t["description"], "claims": t["claims"], "value_sources": t["value_sources"]}, ensure_ascii=False, indent=1)) + "</pre>")
    h.append("</div>")
    return "".join(h)


def build_report(out, data):
    out, data = Path(out), Path(data); parts = [CSS]
    for p in sorted(glob.glob(str(out / "results" / "*.json"))):
        res = json.load(open(p, encoding="utf-8")); parts.append(clip_html(res, data / "wavs" / f"{res['clip_id']}.wav"))
    (out / "report.html").write_text("<meta charset='utf-8'><title>Weakness report</title>" + "".join(parts), encoding="utf-8")


def show_clip(out, data, clip_id):
    from IPython.display import HTML, display
    res = json.load(open(Path(out) / "results" / f"{clip_id}.json", encoding="utf-8"))
    display(HTML(CSS + clip_html(res, Path(data) / "wavs" / f"{clip_id}.wav")))


def listen(data):
    """Audio players + the golden description, before running anything."""
    from IPython.display import Audio, HTML, display
    for g in (json.loads(l) for l in open(Path(data) / "gt.jsonl", encoding="utf-8")):
        display(HTML(f"<h3>{E(g['clip_id'])} · {g['language']} · {g['duration_s']:.1f}s · {E(str(g.get('gender')))} · {E(str(g.get('age_group')))} · {E(str(g.get('scenario')))}</h3>"
                     f"<p><b>Transcript:</b> {E(str(g.get('transcript')))}</p><p><b>Golden description:</b> {E(str(g.get('description')))}</p>"))
        w = Path(data) / "wavs" / f"{g['clip_id']}.wav"
        display(Audio(str(w)) if w.exists() else HTML("<p style='color:#b00'>audio not found for this clip</p>"))
