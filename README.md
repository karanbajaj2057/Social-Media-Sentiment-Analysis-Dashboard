📊 Social Media Sentiment Analysis DashboardAn end-to-end Machine Learning pipeline and interactive dashboard designed to analyze and visualize public sentiment from social media text. This project serves as a proof of work for implementing NLP solutions in real-world business scenarios.  📖 OverviewIn the digital age, brands like Amazon, Netflix, and Zomato process thousands of customer comments daily. Manually analyzing this data is impossible. This project automates that process by classifying text into Positive, Negative, or Neutral sentiments using Machine Learning.  Key FeaturesReal-time Inference: Input a custom comment and get an instant sentiment prediction.  Bulk Data Visualization: Interactive charts (Pie & Bar) showing global sentiment distribution.  Modular Architecture: Clean separation between data simulation, model training, and application deployment.  Industry Standards: Built using TF-IDF vectorization and Logistic Regression for high performance on text data.  🛠️ Tech StackLanguage: Python 3.x  Libraries: Pandas, Scikit-learn, Joblib, NLTK  Visualization: Plotly, Matplotlib, Seaborn  Dashboard Framework: Streamlit  🏗️ Project ArchitectureThe project follows a standard data science lifecycle:  Data Generation: Synthetic social media comments created via src/data_simulator.py.  Preprocessing: Text cleaning, lowercase conversion, and noise removal via src/text_utils.py.  Feature Extraction: Converting text to numerical format using TF-IDF.  Modeling: Training a Logistic Regression classifier.  Deployment: Serving the model via a Streamlit web interface.  📁 Folder StructurePlaintextSocial-Media-Sentiment-Dashboard/
│
├── app/                # Streamlit dashboard application
├── data/               # Raw and synthetic datasets (CSV)
├── models/             # Saved model (.pkl) and vectorizer
├── notebooks/          # Jupyter notebooks for experimentation
├── src/                # Modular Python source code
├── main.py             # Orchestration script to run the pipeline[cite: 1]
├── requirements.txt    # List of dependencies[cite: 1]
└── README.md           # Project documentation[cite: 1]
🚀 Getting Started1. Clone the RepositoryBashgit clone https://github.com/karanbajaj2057/Social-Media-Sentiment-Analysis-Dashboard.git
cd Social-Media-Sentiment-Analysis-Dashboard
2. Install DependenciesBashpip install -r requirements.txt
3. Run the Training PipelineThis will generate data and train the model[cite: 1].Bashpython main.py
4. Launch the DashboardBashstreamlit run app/dashboard.py
📊 Results & EvaluationModel Accuracy: ~90% (on synthetic dataset)[cite: 1].Key Insight: The dashboard effectively identifies negative "app crash" reports vs positive "feature praise," allowing for rapid response to customer issues[cite: 1].👨‍💻 Author
karanbir singh