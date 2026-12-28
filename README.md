# Network-Intruision-detection-system-ScikitLearn-2
An end-to-end machine learning pipeline for network intrusion detection using the CIC-IDS2017 dataset. Implements preprocessing, feature scaling, model comparison, hyperparameter tuning, class balancing, and evaluation using Scikit-learn.
# Network Intrusion Detection Using Scikit-learn

## Project Overview

This project develops a machine learning pipeline for detecting network intrusions using the CIC-IDS2017 dataset.

The main objective is to preprocess network traffic data, train and compare different machine learning algorithms, optimize model performance, and identify whether network traffic is benign or belongs to a particular attack category.

The project uses Scikit-learn to build a complete machine learning workflow, from data preparation and preprocessing to model training, evaluation, and saving the final trained pipeline.

Project Links
Live Demo	[Add deployed application URL here]


## Project Objectives

- Prepare and preprocess network traffic data for machine learning.
- Handle missing values and categorical features.
- Apply feature scaling to numerical data.
- Compare multiple machine learning algorithms.
- Evaluate models using suitable classification metrics.
- Investigate class imbalance using oversampling techniques.
- Select and save the best-performing machine learning pipeline.
- Generate predictions for network traffic samples.

## Dataset

**Dataset:** CIC-IDS2017

**Source:** [CIC-IDS2017 Dataset on Kaggle](https://www.kaggle.com/datasets/dhoogla/cicids2017)

The dataset contains network traffic records representing benign activities and different types of cyberattacks.

For this project, a balanced sampling strategy was used to create a manageable dataset for model development.

- Sampled dataset: 65,213 records
- Number of classes: 15
- Features: 77
- Training records: 52,168
- Testing records: 13,043

Two duplicate records were removed before splitting the data.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- Plotly
- Joblib
- Streamlit

## Machine Learning Workflow

### 1. Data Preparation

The quality-cleaned dataset produced in Project 1 was reused for machine learning.

The data was sampled to manage computational requirements while retaining examples from all 15 traffic classes.

### 2. Data Preprocessing

A Scikit-learn preprocessing pipeline was developed.

It included:

- Median imputation for numerical features.
- Standard scaling of numerical features.
- Encoding of the categorical Protocol feature.
- Exclusion of the target Label and the `_source_file` metadata column.

The preprocessing pipeline was integrated with the machine learning models to ensure consistent transformations.

### 3. Train-Test Splitting

The prepared dataset was divided into:

- Training set: 52,168 records.
- Testing set: 13,043 records.

The test set was kept separate for final model evaluation.

### 4. Model Training and Comparison

Multiple machine learning algorithms were evaluated, including:

- Random Forest Classifier
- Extra Trees Classifier
- Logistic Regression

Random Forest achieved the strongest overall performance among the initial baseline models.

### 5. Class Imbalance Handling

Because the dataset contains significantly different numbers of examples across attack categories, oversampling experiments were performed.

Random Forest with oversampling achieved an improved macro F1-score, helping the model perform more consistently across different classes.

### 6. Final Model Selection

The final Random Forest pipeline was selected and saved using Joblib.

The saved pipeline includes both preprocessing and the trained classifier, allowing new data to be transformed and classified consistently.

## Model Performance

The final Random Forest pipeline achieved the following results on the held-out test set:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.51% |
| Macro F1-Score | 89.45% |
| Weighted F1-Score | 98.55% |

### Feature Importance

The most influential features identified by the final Random Forest model included:

1. Init Bwd Win Bytes
2. Fwd Packet Length Max
3. Fwd Seg Size Min

These features contributed significantly to the model's classification decisions.

### Oversampling Experiment

The oversampling experiment improved the macro F1-score:

- Random Forest with oversampling: approximately 90.97% macro F1-score.
- Random Forest with additional XSS oversampling: approximately 90.93% macro F1-score.

The final saved pipeline and the oversampling experiments are separate results. The final pipeline's reported test metrics are 98.51% accuracy and 89.45% macro F1-score.

## Saved Model

The final trained model was saved using Joblib:

`models/final_random_forest_pipeline.joblib`

This file contains the complete preprocessing and classification pipeline.

## Project Structure

```text
Network-Intrusion-Detection-ML-Pipeline/
│
├── data/
│   └── processed/
│
├── notebooks/
│
├── models/
│   └── final_random_forest_pipeline.joblib
│
├── reports/
│
├── app.py
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

*Adjust this structure to match the files and folders actually included in your repository.*

## Installation and Usage

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Network-Intrusion-Detection-ML-Pipeline
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the Dataset

Download the CIC-IDS2017 dataset from Kaggle and prepare the processed dataset required by the project.

### 6. Run the Project

Execute the notebooks or Python scripts in the appropriate order to preprocess the data, train the models, and evaluate their performance.

If the Streamlit application is included:

```bash
streamlit run app.py
```

## Project Links

- **GitHub Repository:** [Add Project 2 Repository URL](YOUR_REPOSITORY_URL)
- **Live Demo:** Not deployed yet. Add the public application URL after deployment.
- **Dataset:** [CIC-IDS2017 on Kaggle](https://www.kaggle.com/datasets/dhoogla/cicids2017)
- **Project Screenshots:** Add screenshots in the `screenshots/` folder.

## Learning Outcomes

Through this project, I gained practical experience in:

- Developing end-to-end machine learning pipelines.
- Applying data preprocessing techniques.
- Comparing different classification algorithms.
- Understanding class imbalance in cybersecurity datasets.
- Improving model performance through oversampling.
- Evaluating models using accuracy, precision, recall, and F1-score.
- Saving and reusing complete Scikit-learn pipelines.

## Conclusion

This project demonstrates how traditional machine learning algorithms can be applied to network intrusion detection. The final Random Forest pipeline achieved 98.51% test accuracy and a macro F1-score of 89.45%, providing a strong baseline for classifying benign and malicious network traffic.

The project also demonstrates the importance of preprocessing, model comparison, and class imbalance handling when developing machine learning solutions for cybersecurity.
