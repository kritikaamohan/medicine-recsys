# 💊 MediGuide

A symptom guide that tells you what your symptoms might point to, how well they match, what you can do at home, and which medicines other patients rated well. It works without an account, and it is honest about what it does not know.

**Try it:** https://kritikamohan-medicine-recsys.streamlit.app/

**Built by:** Kritika Mohan, Zidio Internship Project 2 (Personalized Healthcare & Medicine Recommendation System)

> ⚠️ **Please note:** MediGuide is a learning project. It gives general information only. It is not a diagnosis and not medical advice. Check with a doctor or pharmacist before taking any medicine, and don't enter real medical records.

## What it does

You pick your symptoms, add your age and any medicine allergies, and MediGuide shows the three closest matching conditions out of 41. For each one you get:

- a plain-language description and a few self-care tips,
- how many of the condition's usual symptoms you reported (Strong, Possible or Weak match),
- other symptoms that often go with it, so you know what to tell a doctor,
- for 18 conditions, medicines that other patients rated well, with anything you are allergic to left out,
- a PDF report you can take to a doctor.

If you choose symptoms like chest pain or breathlessness, it shows an urgent-care warning no matter what the model predicts.

## Guest first, account optional

Anyone can use MediGuide straight away. It asks only for symptoms, age and optional allergies. There's no name, no email and no password, and the app stores nothing about a guest.

If you come back often and want to keep track, you can create an account. Then your checks are saved under **My history**, where you can export them as CSV, reopen a past check, download its PDF, or delete everything.

## How it works

1. A Random Forest (200 trees) compares your symptoms with the symptom patterns of 41 conditions.
2. For the top three conditions, the app counts how many typical symptoms you matched. I show this instead of the model's probabilities, because those spread across 41 classes and look misleadingly low.
3. Medicines come from Drugs.com patient reviews. A medicine's score rewards ratings that other readers found useful, and pulls medicines with very few reviews towards the condition's average, so three perfect reviews can't beat two hundred good ones.
4. Passwords are never stored. Only a random salt and a PBKDF2-HMAC-SHA256 hash are kept.

## What I found in the data

Most of the work was checking whether the accuracy could be trusted.

- The training file has **4,920 rows but only 304 are unique**. Every condition is repeated 120 times.
- On a normal random split, **1,470 of the 1,476 test rows** (99.6%) had an identical copy in the training set, so the 100% accuracy only meant memorisation.
- After removing duplicates it still scored 100% on complete symptom lists, because each condition has its own small set of symptoms. The data looks synthetic and easy.
- So I tested it with fewer symptoms (5-fold cross-validation on the 304 unique rows):

| Symptoms given | Top-1 | Top-3 |
|---|---|---|
| 100% | 100% | 100% |
| 75% | 98.4% | 100% |
| 50% | 85.9% | 98.4% |
| 30% | 62.5% | 85.8% |

That is why the app shows three candidates and warns you when you enter fewer than three symptoms. These numbers come from one random run, so they can move by a few points.

- Two columns were both named `fluid_overload`. One was all zeros, so I kept the real one.
- `medications.csv` looked shifted by one row (Pneumonia listed laxatives), so I didn't use it.

## For admins

Admin status isn't stored in the database. The admin usernames are set in a private setting called `MEDIGUIDE_ADMINS` (an environment variable, or a Streamlit secret online), so there is no default admin password and nothing secret on GitHub.

An admin who signs in sees a console with four sections: Overview, Analytics, Dataset explorer and User management. It shows totals and reference data only. It never shows passwords or anyone's health details.

## Run it on your computer

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run app.py
```

To try the admin console, set the admin name in the same window before starting the app:

```bash
$env:MEDIGUIDE_ADMINS = "your_admin_username"      # PowerShell
streamlit run app.py
```

Then create an account with exactly that username.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

There are 15 tests. They cover the model files and predictions, the medicine rankings, account creation and login, password hashing, history privacy, usage statistics, deleting users, and PDF creation.

## What's in the repository

```
app.py            the pages patients see and the sidebar login
admin_view.py     the admin console
db.py             accounts, saved history and statistics (SQLite)
report.py         builds the PDF report
models/           the trained model and its list of symptoms
outputs/          medicine rankings, descriptions, precautions, symptom profiles, stress-test results
notebooks/        data cleaning and evaluation
tests/            unit tests
docs/             data dictionary
```

## Limits you should know about

- The symptom data looks synthetic, so the accuracy doesn't describe real patients.
- Only 18 of the 41 conditions have medicine suggestions. For the rest, the app says to see a doctor.
- Drug ratings are patient opinions, not clinical evidence.
- The allergy filter matches medicine names only, not ingredients, and brand and generic names are listed separately.
- The list of warning symptoms is my own and hasn't been reviewed by a doctor.
- On the online app, accounts live in a local file that can reset when the app restarts, so saved history there is demo-level.

## Data and credits

- Symptom and condition files: a public Kaggle disease-symptom dataset.
- Drug reviews: the Drug Review Dataset (Drugs.com) from the UCI Machine Learning Repository.

The raw data isn't included in this repository. Check each dataset's license on its source page before reusing it.


## Tech stack

Python 3.11, pandas, NumPy, scikit-learn, joblib, Streamlit, ReportLab and SQLite. Deployed on Streamlit Community Cloud.
