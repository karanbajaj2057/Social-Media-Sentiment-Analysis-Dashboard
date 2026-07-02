# Social Media Sentiment Analysis Dashboard

An end-to-end machine learning pipeline and interactive dashboard for analyzing
public sentiment from social media text. The project demonstrates a practical
NLP workflow for classifying text as positive, negative, or neutral.

## Overview

Brands process thousands of customer comments every day. This project automates
part of that review process by training a sentiment classifier and serving the
results through an interactive Streamlit dashboard.

## Key Features

- Real-time inference for custom comments
- Bulk sentiment visualization with pie and bar charts
- Modular data simulation, text cleaning, model training, and dashboard code
- TF-IDF vectorization with a logistic regression classifier

## Tech Stack

- Python 3.x
- pandas, scikit-learn, joblib, NLTK
- Plotly, matplotlib, seaborn
- Streamlit

## Project Architecture

The project follows a standard data science lifecycle:

1. Generate synthetic social media comments with `src/data_simulator.py`.
2. Clean text with `src/text_utils.py`.
3. Convert text to TF-IDF features.
4. Train a logistic regression classifier.
5. Serve the model through a Streamlit dashboard.

## Folder Structure

```text
Social-Media-Sentiment-Analysis-Dashboard/
├── data/               # Raw and synthetic datasets
├── image/              # Dashboard screenshots
├── src/                # Dashboard and reusable Python modules
├── main.py             # Training pipeline entrypoint
├── requirements.txt    # Python dependencies
└── README.md
```

## Getting Started

1. Clone the repository.

```bash
git clone https://github.com/karanbajaj2057/Social-Media-Sentiment-Analysis-Dashboard.git
cd Social-Media-Sentiment-Analysis-Dashboard
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Run the training pipeline.

```bash
python main.py
```

This generates the model artifacts used by the dashboard.

4. Launch the dashboard.

```bash
streamlit run src/dashboard.py
```

## Results

- Model accuracy: approximately 90% on the synthetic dataset.
- Key insight: the dashboard separates negative app-crash reports from positive
  feature praise so teams can triage customer sentiment quickly.

## Author

Karanbir Singh
