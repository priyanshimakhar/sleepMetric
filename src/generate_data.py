"""Creates a synthetic dataset in the same format as the Kaggle
'Sleep Health and Lifestyle Dataset'. To use the real data, download it from
Kaggle and save it as data/sleep_health_dataset.csv (same column names)."""
import numpy as np, pandas as pd

def make(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    labels = rng.choice(["None", "Insomnia", "Sleep Apnea"], size=n, p=[0.55, 0.20, 0.25])
    rows = []
    jobs = ["Software Engineer", "Doctor", "Nurse", "Teacher", "Student",
            "Accountant", "Salesperson", "Other"]
    for y in labels:
        if y == "None":
            age, dur, q, st, act = rng.normal(35, 9), rng.normal(7.3, .6), rng.normal(7.8, 1.1), rng.normal(4.2, 1.5), rng.normal(62, 20)
            hr, steps = rng.normal(69, 4), rng.normal(7500, 1800)
            bmi = rng.choice(["Normal", "Overweight", "Obese"], p=[.78, .20, .02])
        elif y == "Insomnia":
            age, dur, q, st, act = rng.normal(40, 10), rng.normal(6.1, .6), rng.normal(5.6, 1.2), rng.normal(6.9, 1.3), rng.normal(48, 20)
            hr, steps = rng.normal(75, 5), rng.normal(5800, 1800)
            bmi = rng.choice(["Normal", "Overweight", "Obese"], p=[.50, .45, .05])
        else:
            age, dur, q, st, act = rng.normal(51, 8), rng.normal(6.9, .8), rng.normal(6.0, 1.3), rng.normal(6.0, 1.6), rng.normal(55, 22)
            hr, steps = rng.normal(79, 5), rng.normal(6400, 2000)
            bmi = rng.choice(["Normal", "Overweight", "Obese"], p=[.10, .55, .35])
        if rng.random() < 0.08:          # include some children and teenagers
            age = rng.uniform(1, 18)
        rows.append(dict(
            Age=int(np.clip(age, 1, 80)),
            Gender=rng.choice(["Male", "Female"]),
            Occupation=rng.choice(jobs),
            Sleep_Duration=round(float(np.clip(dur, 3.5, 10)), 1),
            Quality_of_Sleep=int(np.clip(round(q), 1, 10)),
            Physical_Activity=int(np.clip(act, 0, 180)),
            Stress_Level=int(np.clip(round(st), 1, 10)),
            BMI_Category=bmi,
            Heart_Rate=int(np.clip(hr, 50, 110)),
            Daily_Steps=int(np.clip(steps, 1000, 20000) // 100 * 100),
            Sleep_Disorder=y))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = make()
    df.to_csv("data/sleep_health_dataset.csv", index=False)
    print("Saved data/sleep_health_dataset.csv", df.shape)
