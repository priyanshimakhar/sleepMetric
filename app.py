"""SleepMetric: Sleep Disorder Detector (Gradio app)."""
import joblib, pandas as pd, gradio as gr

model = joblib.load("models/sleepmetric_model.joblib")
TIPS = {
    "None": "Your pattern looks balanced. Keep a steady bedtime and stay active.",
    "Insomnia": "Short, restless sleep with high stress is the main signal. Wind down screens an hour before bed and limit caffeine after noon.",
    "Sleep Apnea": "Weight, heart rate and sleep quality point to breathing-related disruption. Consider talking to a doctor about a sleep study.",
}
CSS = """
.gradio-container{background:linear-gradient(160deg,#f3f6ff,#e6f2ff 60%,#f1ecff)!important;font-family:'Nunito Sans',sans-serif}
#title h1{color:#27304f;margin-bottom:0} #title p{color:#6b7599}
button.primary{background:linear-gradient(135deg,#6f7df0,#8f9bff)!important;border:0!important}
"""

def predict(age, gender, occupation, duration, quality, activity, stress, bmi, hr, steps):
    row = pd.DataFrame([dict(Age=age, Gender=gender, Occupation=occupation or "Other",
        Sleep_Duration=duration, Quality_of_Sleep=quality, Physical_Activity=activity,
        Stress_Level=stress, BMI_Category=bmi, Heart_Rate=hr, Daily_Steps=steps)])
    proba = model.predict_proba(row)[0]
    scores = {c: float(p) for c, p in zip(model.classes_, proba)}
    top = max(scores, key=scores.get)
    return scores, f"### {top}\n{TIPS[top]}\n\n*Not medical advice.*"

with gr.Blocks(css=CSS, theme=gr.themes.Soft(primary_hue="indigo")) as demo:
    gr.Markdown("# SleepMetric\nSleep Disorder Detector: ML project", elem_id="title")
    with gr.Row():
        with gr.Column():
            age = gr.Number(label="Age (years)", precision=0, minimum=1, maximum=100)
            gender = gr.Radio(["Male", "Female"], label="Gender", value="Male")
            occ = gr.Dropdown(["Software Engineer", "Doctor", "Nurse", "Teacher", "Student",
                               "Accountant", "Salesperson", "Other"], label="Occupation",
                              allow_custom_value=True, value="Student")
            dur = gr.Number(label="Sleep duration (hours)")
            qual = gr.Number(label="Sleep quality (1-10)", precision=0)
            act = gr.Number(label="Physical activity (min/day)", precision=0)
            st = gr.Number(label="Stress level (1-10)", precision=0)
            bmi = gr.Dropdown(["Normal", "Overweight", "Obese"], label="BMI category", value="Normal")
            hr = gr.Number(label="Heart rate (bpm)", precision=0)
            steps = gr.Number(label="Daily steps", precision=0)
            btn = gr.Button("Analyse my sleep", variant="primary")
        with gr.Column():
            label = gr.Label(label="Probabilities")
            advice = gr.Markdown()
    btn.click(predict, [age, gender, occ, dur, qual, act, st, bmi, hr, steps], [label, advice])

if __name__ == "__main__":
    demo.launch()
