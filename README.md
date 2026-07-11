# Email / SMS Spam Classifier

A Streamlit web app that classifies SMS and email messages as **spam** or **not spam** using a pre-trained scikit-learn model and TF-IDF vectorizer.

Paste a single message, run batch predictions on a CSV, or review your session history — all from a simple local UI.

---

## Features

| Feature | Description |
|---------|-------------|
| **Single-message classification** | Paste or type a message and get an instant spam / not-spam result |
| **Confidence scores** | Optional probability output with an adjustable spam threshold |
| **Live message stats** | Character count, links, digits, uppercase ratio, and more |
| **Explainability** | Top spam / not-spam token indicators (for linear models) |
| **Batch mode** | Upload a CSV, pick the message column, and download labeled results |
| **Session history** | View and export recent predictions from the current session |
| **Example messages** | Quick-fill samples from the sidebar |

---

## Tech Stack

- **Python** — core language
- **Streamlit** — web UI
- **scikit-learn** — trained classifier (`model.pkl`)
- **TF-IDF** — text vectorization (`vectorizer.pkl`)
- **NLTK** — tokenization, stopwords, and Porter stemming
- **pandas / numpy** — data handling

### Text preprocessing pipeline

1. Lowercase the message
2. Tokenize with NLTK
3. Remove non-alphanumeric tokens
4. Drop English stopwords and punctuation
5. Apply Porter stemming
6. Vectorize with TF-IDF and predict with the saved model

---

## Project Structure

```
sms-spam classifier/
├── app.py              # Streamlit application
├── model.pkl           # Trained classifier (required)
├── vectorizer.pkl      # Fitted TF-IDF vectorizer (required)
├── requirements.txt    # Python dependencies
├── run_app.bat         # Windows launcher (optional)
└── README.md
```

> **Note:** `model.pkl` (~11 MB) and `vectorizer.pkl` must be present in the project folder for the app to run. Include them in your repo or document how to regenerate them if you keep them out of git.

---

## Prerequisites

- Python **3.9+** (tested with 3.12)
- pip

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd "sms-spam classifier"
```

### 2. Create a virtual environment (recommended)

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK data

The app uses NLTK stopwords and tokenization. Run this once after installing:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

---

## Run the App

From the project directory:

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (default: `http://localhost:8501`).

**Windows shortcut:** double-click `run_app.bat` or run it from a terminal.

---

## Usage

### Single message

1. Open the **Single message** tab
2. Paste or type your SMS / email text
3. Click **Predict**
4. Adjust **Spam threshold** and toggles in the sidebar as needed

### Batch (CSV)

1. Open the **Batch (CSV)** tab
2. Upload a CSV file with a column containing message text
3. Select the message column and row limit
4. Click **Run batch classification**
5. Download `spam_results.csv` with `spam_label` and `spam_confidence` columns

### History

Predictions from the **Single message** tab are saved for the current session. Export them as CSV from the **History** tab.

---

## Model Artifacts

The app loads two pickle files at startup:

| File | Role |
|------|------|
| `vectorizer.pkl` | Fitted `TfidfVectorizer` — transforms raw text into features |
| `model.pkl` | Trained classifier — outputs spam (1) or not spam (0) |

Both files must sit in the same directory as `app.py`.

---

## Troubleshooting

### `FileNotFoundError: vectorizer.pkl` or `model.pkl`

Ensure both pickle files are in the project root next to `app.py`.

### NLTK errors (`LookupError: stopwords`, tokenization failures)

Download required NLTK corpora:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### App won't start / import errors

Reinstall dependencies inside your virtual environment:

```bash
pip install -r requirements.txt
```

### Low confidence on short messages

Very short texts have fewer features. Include the full message (links, numbers, etc.) for better results.

---

## Disclaimer

This tool provides an automated estimate and may be incorrect. Always verify suspicious links and requests before acting on them.

---

## License

MIT — free to use, modify, and distribute.
