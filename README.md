# SleepMetric: Sleep Disorder Detector (ML project)

SleepMetric predicts whether a person's sleep pattern is **healthy**, or points to **insomnia** or **sleep apnea**, using lifestyle and health details.

## Inputs
Age, gender, occupation, sleep duration, sleep quality (1-10), physical activity (min/day), stress level (1-10), BMI category, heart rate and daily steps.

## Project structure
```
SleepMetric/
├── app.py                      # Gradio web app (light theme)
├── requirements.txt
├── data/sleep_health_dataset.csv
├── src/generate_data.py        # builds the dataset
├── src/train.py                # trains and compares 3 models
├── models/                     # saved model, metrics, confusion matrix
├── notebooks/SleepMetric.ipynb # run everything in Google Colab
└── ui/sleepmetric_ui.html      # interface preview
```

## Run it
```bash
pip install -r requirements.txt
python src/generate_data.py   # skip if you use the Kaggle CSV
python src/train.py
python app.py
```

## Models compared
Logistic Regression, Random Forest and Gradient Boosting, scored with 5-fold cross-validation and a held-out test set (macro F1). The best one is saved to `models/`.

## Dataset note
`data/sleep_health_dataset.csv` is a **synthetic dataset** in the same format as the Kaggle *Sleep Health and Lifestyle Dataset*, so the project runs without downloads. To use the real data, save the Kaggle file under the same name with these columns: `Age, Gender, Occupation, Sleep_Duration, Quality_of_Sleep, Physical_Activity, Stress_Level, BMI_Category, Heart_Rate, Daily_Steps, Sleep_Disorder` (blank disorder = `None`), then re-run `src/train.py`.

## Disclaimer
Educational project. Not medical advice.
