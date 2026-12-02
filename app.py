import inspect
import json
import pathlib

import gradio as gr
import joblib
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parent
model = joblib.load(BASE / "models" / "sleepmetric_model.joblib")

# Shown in the footer chip; the app still works if metrics.json is missing.
try:
    _m = json.loads((BASE / "models" / "metrics.json").read_text())
    MODEL_NOTE = (f"{_m['best_model']} \u00b7 {_m['results'][_m['best_model']]['test_accuracy'] * 100:.0f}% "
                  "test accuracy (synthetic data)")
except Exception:
    MODEL_NOTE = "Trained on a synthetic sleep-health dataset"

LABELS = {
    "None": dict(name="Healthy pattern", color="#2fa584", soft="#e2f6ef", icon="\u2728",
                 tip="Your pattern looks balanced. Keep a steady bedtime and stay active."),
    "Insomnia": dict(name="Possible insomnia", color="#e08a45", soft="#fdeede", icon="\U0001F319",
                     tip="Short, restless sleep with high stress is the main signal. Wind down screens an "
                         "hour before bed and limit caffeine after noon."),
    "Sleep Apnea": dict(name="Possible sleep apnea", color="#6572e8", soft="#e8eafd", icon="\U0001FAC1",
                        tip="Weight, heart rate and sleep quality point to breathing-related disruption. "
                            "Consider talking to a doctor about a sleep study."),
}
ORDER = ["None", "Insomnia", "Sleep Apnea"]

OCCUPATIONS = ["Software Engineer", "Doctor", "Nurse", "Teacher", "Student",
               "Accountant", "Salesperson", "Other"]

# Sample people to try with one click:
# (age, gender, job, hours, quality, activity, stress, bmi, heart rate, steps)
SAMPLES = {
    "healthy": (32, "Female", "Teacher", 7.5, 8, 65, 3, "Normal", 68, 8000),
    "insomnia": (40, "Male", "Software Engineer", 5.9, 5, 40, 8, "Overweight", 76, 5200),
    "apnea": (54, "Male", "Accountant", 6.8, 6, 45, 6, "Obese", 80, 5800),
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=Nunito+Sans:wght@400;600;700&display=swap');
.gradio-container{
  --sm-ink:#243050; --sm-muted:#66719a; --sm-card:#ffffff; --sm-line:#e4e9f8; --sm-bg:#eef2ff;
  max-width:1180px!important; margin:0 auto!important;
  font-family:'Nunito Sans',ui-sans-serif,system-ui,sans-serif!important;
  background:radial-gradient(60rem 28rem at 0% -10%,#dfe8ff 0,transparent 60%),
             radial-gradient(50rem 26rem at 100% 0%,#ece3ff 0,transparent 55%),#f4f7ff!important;
}
.dark .gradio-container{
  --sm-ink:#e8ebff; --sm-muted:#9ea8d2; --sm-card:#1f2440; --sm-line:#323a63; --sm-bg:#171b33;
  background:radial-gradient(60rem 28rem at 0% -10%,#232b57 0,transparent 60%),#12162b!important;
}
footer{display:none!important}

/* hero */
.sm-hero{display:flex;align-items:center;gap:18px;padding:22px 6px 6px}
.sm-logo{width:58px;height:58px;border-radius:18px;display:grid;place-items:center;font-size:30px;
  background:linear-gradient(135deg,#6572e8,#9aa6ff);box-shadow:0 14px 28px -12px rgba(101,114,232,.8)}
.sm-hero h1{font-family:'Bricolage Grotesque',sans-serif;font-size:clamp(1.9rem,4vw,2.7rem);line-height:1.05;
  margin:0;color:var(--sm-ink);letter-spacing:-.02em}
.sm-hero p{margin:6px 0 0;color:var(--sm-muted);font-size:1.02rem}
.sm-pills{display:flex;flex-wrap:wrap;gap:8px;padding:10px 6px 4px}
.sm-pill{background:var(--sm-card);border:1px solid var(--sm-line);color:var(--sm-muted);
  padding:5px 12px;border-radius:99px;font-size:.82rem;font-weight:600}

/* input cards */
.sm-card{background:var(--sm-card)!important;border:1px solid var(--sm-line)!important;
  border-radius:22px!important;padding:18px 20px!important;
  box-shadow:0 18px 40px -28px rgba(70,85,190,.55)!important;gap:10px!important}
.sm-step{display:flex;align-items:center;gap:10px;font-family:'Bricolage Grotesque',sans-serif;
  font-weight:700;font-size:1.05rem;color:var(--sm-ink);margin-bottom:2px}
.sm-step b{width:26px;height:26px;border-radius:50%;display:inline-grid;place-items:center;
  background:#6572e8;color:#fff;font-size:.8rem}
.sm-samples-title{font-size:.85rem;color:var(--sm-muted);margin:4px 2px 0}
button.primary{background:linear-gradient(135deg,#6572e8,#8f9bff)!important;border:0!important;
  border-radius:16px!important;font-weight:700!important;font-size:1.02rem!important;
  padding:14px!important;box-shadow:0 14px 26px -14px rgba(101,114,232,.9)!important}
button.secondary{border-radius:12px!important;font-weight:600!important}

/* result */
.sm-result{position:sticky;top:14px}
.sm-empty{text-align:center;padding:40px 18px;color:var(--sm-muted)}
.sm-empty .moon{font-size:54px;display:block;margin-bottom:8px}
.sm-empty h3{font-family:'Bricolage Grotesque',sans-serif;color:var(--sm-ink);margin:0 0 6px;font-size:1.25rem}
.sm-res{padding:6px 2px 2px;color:var(--sm-ink)}
.sm-top{display:flex;align-items:center;gap:20px;flex-wrap:wrap}
.sm-ring{position:relative;width:140px;height:140px;flex:none}
.sm-ring svg{width:100%;height:100%;transform:rotate(-90deg)}
.sm-ring .mid{position:absolute;inset:0;display:grid;place-content:center;text-align:center}
.sm-ring .mid b{font-family:'Bricolage Grotesque',sans-serif;font-size:2rem;line-height:1}
.sm-ring .mid small{color:var(--sm-muted);font-size:.72rem}
.sm-badge{display:inline-block;padding:5px 12px;border-radius:99px;font-weight:700;font-size:.82rem}
.sm-top h2{font-family:'Bricolage Grotesque',sans-serif;margin:8px 0 0;font-size:1.55rem;
  color:var(--sm-ink);line-height:1.1}
.sm-bars{margin:18px 0 6px;display:grid;gap:11px}
.sm-bar .row{display:flex;justify-content:space-between;font-size:.88rem;font-weight:700;margin-bottom:5px}
.sm-bar .track{height:10px;border-radius:99px;background:var(--sm-bg);overflow:hidden}
.sm-bar .fill{height:100%;border-radius:99px}
.sm-advice{margin-top:16px;padding:13px 15px;border-radius:16px;font-size:.93rem;line-height:1.5;color:#243050}
.sm-h{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;margin:18px 0 8px;font-size:1rem}
.sm-notes{display:grid;gap:7px;margin:0;padding:0;list-style:none}
.sm-notes li{display:flex;gap:9px;align-items:flex-start;font-size:.9rem;padding:8px 11px;
  border-radius:12px;background:var(--sm-bg)}
.sm-notes .dot{width:9px;height:9px;border-radius:50%;margin-top:6px;flex:none}
.sm-note{margin-top:14px;font-size:.78rem;color:var(--sm-muted)}
.sm-foot{text-align:center;color:var(--sm-muted);font-size:.8rem;padding:6px 0 14px}
"""

HERO = f"""
<div class="sm-hero">
  <div class="sm-logo">\U0001F319</div>
  <div><h1>SleepMetric</h1>
  <p>Tell us about your sleep and lifestyle. We\u2019ll estimate whether it looks healthy, or points to insomnia or sleep apnea.</p></div>
</div>
<div class="sm-pills">
  <span class="sm-pill">\u23F1 Takes about a minute</span>
  <span class="sm-pill">\U0001F512 Nothing is stored</span>
  <span class="sm-pill">\U0001F9E0 {MODEL_NOTE}</span>
</div>
"""

EMPTY = """
<div class="sm-empty"><span class="moon">\U0001F634</span>
<h3>Your result will appear here</h3>
<p>Fill in the three steps on the left, or tap a sample person, then press <b>Analyse my sleep</b>.</p></div>
"""


def _step(n, title):
    return f'<div class="sm-step"><b>{n}</b>{title}</div>'


def _notes(age, duration, quality, activity, stress, bmi, hr, steps):
    """Plain-language observations about the inputs (rules of thumb, not model explanations)."""
    good, warn = "#2fa584", "#e08a45"
    out = []
    if duration < 6.5:
        out.append((warn, f"Sleep duration of {duration:g} h is below the 7\u20139 h adults usually need."))
    elif duration > 9.5:
        out.append((warn, f"Sleep duration of {duration:g} h is longer than the usual 7\u20139 h."))
    else:
        out.append((good, f"Sleep duration of {duration:g} h is within a healthy range."))
    if stress >= 7:
        out.append((warn, f"Stress level {stress}/10 is high, and often goes with restless sleep."))
    elif stress <= 4:
        out.append((good, f"Stress level {stress}/10 is low."))
    if quality <= 5:
        out.append((warn, f"Sleep quality {quality}/10 is on the low side."))
    elif quality >= 8:
        out.append((good, f"Sleep quality {quality}/10 is good."))
    if hr >= 78:
        out.append((warn, f"Resting heart rate of {hr} bpm is on the high side."))
    if steps < 5000 or activity < 30:
        out.append((warn, "Low daily movement (under 5,000 steps or 30 min of activity) can affect sleep."))
    elif steps >= 8000 and activity >= 45:
        out.append((good, "Good daily movement supports better sleep."))
    if bmi == "Obese":
        out.append((warn, "BMI in the obese range is linked with breathing-related sleep problems."))
    return out[:6]


def render(scores, top, notes):
    info = LABELS[top]
    pct = scores[top] * 100
    circ = 2 * 3.14159 * 54
    ring = (f'<svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="54" fill="none" stroke="#e4e9f8" '
            f'stroke-width="11"/><circle cx="60" cy="60" r="54" fill="none" stroke="{info["color"]}" '
            f'stroke-width="11" stroke-linecap="round" stroke-dasharray="{circ * pct / 100:.1f} {circ:.1f}"/></svg>')
    bars = ""
    for k in ORDER:
        p = scores.get(k, 0) * 100
        bars += (f'<div class="sm-bar"><div class="row"><span>{LABELS[k]["name"]}</span><span>{p:.0f}%</span></div>'
                 f'<div class="track"><div class="fill" style="width:{max(p, 1.5):.1f}%;background:{LABELS[k]["color"]}">'
                 f'</div></div></div>')
    items = "".join(f'<li><span class="dot" style="background:{c}"></span><span>{t}</span></li>' for c, t in notes)
    return f"""
<div class="sm-res">
  <div class="sm-top">
    <div class="sm-ring">{ring}<div class="mid"><b>{pct:.0f}%</b><small>confidence</small></div></div>
    <div>
      <span class="sm-badge" style="background:{info['soft']};color:{info['color']}">{info['icon']} Most likely</span>
      <h2>{info['name']}</h2>
    </div>
  </div>
  <div class="sm-bars">{bars}</div>
  <div class="sm-advice" style="background:{info['soft']};border-left:4px solid {info['color']}">{info['tip']}</div>
  <div class="sm-h">Things we noticed</div>
  <ul class="sm-notes">{items}</ul>
  <div class="sm-note">Not medical advice. If you are worried about your sleep, please see a doctor.</div>
</div>"""


LIMITS = [("Age", 1, 100), ("Sleep duration", 1, 14), ("Sleep quality", 1, 10), ("Physical activity", 0, 600),
          ("Stress level", 1, 10), ("Heart rate", 30, 220), ("Daily steps", 0, 60000)]


def problem(msg):
    return (f'<div class="sm-empty"><span class="moon">\u26A0\uFE0F</span><h3>Please check your details</h3>'
            f'<p>{msg}</p></div>')


def predict(age, gender, occupation, duration, quality, activity, stress, bmi, hr, steps):
    vals = [age, duration, quality, activity, stress, hr, steps]
    for (name, lo, hi), v in zip(LIMITS, vals):
        if v is None or v == "":
            return problem(f"Please enter a value for <b>{name}</b>.")
        if not lo <= v <= hi:
            return problem(f"<b>{name}</b> should be between {lo} and {hi}.")
    row = pd.DataFrame([dict(Age=age, Gender=gender, Occupation=occupation or "Other",
                             Sleep_Duration=duration, Quality_of_Sleep=quality, Physical_Activity=activity,
                             Stress_Level=stress, BMI_Category=bmi, Heart_Rate=hr, Daily_Steps=steps)])
    proba = model.predict_proba(row)[0]
    scores = {c: float(p) for c, p in zip(model.classes_, proba)}
    top = max(scores, key=scores.get)
    notes = _notes(age, duration, quality, activity, stress, bmi, hr, steps)
    return render(scores, top, notes)


# Gradio 6 moved css/theme from Blocks() to launch(); support both old and new versions.
THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", radius_size="lg")
NEW_API = "css" in inspect.signature(gr.Blocks.launch).parameters
BLOCKS_KW = {"title": "SleepMetric"} if NEW_API else {"title": "SleepMetric", "css": CSS, "theme": THEME}
LAUNCH_KW = {"css": CSS, "theme": THEME} if NEW_API else {}

with gr.Blocks(**BLOCKS_KW) as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=6):
            gr.HTML('<div class="sm-samples-title">No data handy? Try a sample person:</div>')
            with gr.Row():
                b_h = gr.Button("\U0001F60A Healthy sleeper", size="sm")
                b_i = gr.Button("\U0001F319 Restless sleeper", size="sm")
                b_a = gr.Button("\U0001F4A4 Tired and snoring", size="sm")

            with gr.Column(elem_classes="sm-card"):
                gr.HTML(_step(1, "About you"))
                with gr.Row():
                    age = gr.Number(label="Age (years)", info="1 to 100", precision=0, value=None)
                    gender = gr.Radio(["Male", "Female"], value="Female", label="Gender")
                occ = gr.Dropdown(OCCUPATIONS, value="Teacher", label="Occupation")

            with gr.Column(elem_classes="sm-card"):
                gr.HTML(_step(2, "Your sleep"))
                dur = gr.Number(label="Sleep duration (hours per night)", info="For example 6.5", value=None)
                with gr.Row():
                    qual = gr.Number(label="Sleep quality", info="1 = poor, 10 = great", precision=0, value=None)
                    st = gr.Number(label="Stress level", info="1 = calm, 10 = high", precision=0, value=None)

            with gr.Column(elem_classes="sm-card"):
                gr.HTML(_step(3, "Lifestyle and health"))
                bmi = gr.Radio(["Normal", "Overweight", "Obese"], value="Normal", label="BMI category")
                with gr.Row():
                    act = gr.Number(label="Physical activity (min per day)", info="For example 45", precision=0, value=None)
                    hr = gr.Number(label="Resting heart rate (bpm)", info="For example 72", precision=0, value=None)
                steps = gr.Number(label="Daily steps", info="For example 7000", precision=0, value=None)

            btn = gr.Button("Analyse my sleep", variant="primary")

        with gr.Column(scale=5, elem_classes=["sm-card", "sm-result"]):
            out = gr.HTML(EMPTY)

    inputs = [age, gender, occ, dur, qual, act, st, bmi, hr, steps]

    def _fill(key):
        return lambda: list(SAMPLES[key])

    for b, k in ((b_h, "healthy"), (b_i, "insomnia"), (b_a, "apnea")):
        b.click(_fill(k), None, inputs).then(predict, inputs, out)
    btn.click(predict, inputs, out)

if __name__ == "__main__":
    demo.launch(**LAUNCH_KW)
