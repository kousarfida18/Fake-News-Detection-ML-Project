# Explainable Machine Learning for Fake News Detection: Model Performance and Generalization Analysis

## Project Overview
This project focuses on detecting Fake and Real news using Machine Learning techniques. It evaluates different models and analyzes their performance on chronologically separated news data.

The main objective is to compare model performance and investigate how well models generalize to unseen future data.

## Objectives
- Detect Fake and Real news using Machine Learning.
- Compare the performance of multiple classification models.
- Analyze model performance using evaluation metrics.
- Investigate the effect of source-related features on model performance.
- Study model generalization using chronological train-test splitting.

## Dataset
The project uses the Fake News dataset containing two files:
- Fake.csv
- True.csv

After data cleaning and preprocessing, the final dataset contains **39,099 news records**:
- Fake News: 17,902
- Real News: 21,197

*Note: Dataset files are not included in this repository.*

## Data Preprocessing
The following preprocessing steps were performed:
- Data cleaning and handling missing values.
- Duplicate removal.
- Date conversion and chronological sorting.
- Text preprocessing.
- Label encoding for Fake and Real news.

## Machine Learning Models
Four classification models were implemented:
1. Logistic Regression
2. Linear Support Vector Machine (SVM)
3. Random Forest
4. XGBoost

## Feature Extraction
TF-IDF (Term Frequency-Inverse Document Frequency) was used to convert news text into numerical features.

## Evaluation Strategy
A chronological train-test split was used:
- Training Data: 2015–2016
- Testing Data: 2017
- 2018 records were excluded due to limited data.

This approach evaluates model performance on later unseen news data.

## Results

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 90.79% |
| Linear SVM | 96.59% |
| Random Forest | 95.24% |
| XGBoost | 99.55% |

XGBoost achieved the highest accuracy in the temporal test.

## Reuters Feature Analysis
Feature importance analysis showed that the Reuters-related feature had substantial influence on XGBoost predictions.

After removing this feature, XGBoost accuracy decreased to **87.43%**.

This indicates that the model may rely heavily on source-related information, highlighting a potential shortcut-learning and generalization concern.

## Project Structure
```text
Fake-News-Detection-ML-Project/
│
├── Fake_News_Detection_Project.ipynb
├── graphs/
│   ├── 01_class_distribution.png
│   ├── 02_yearly_fake_real_news.png
│   └── Other graph files
│
├── README.md
└── requirements.txt
```

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook

## Limitations
- The dataset covers a limited time period.
- Source-related patterns may influence model predictions.
- High accuracy does not necessarily guarantee strong generalization.
- Further testing on independent and more recent datasets is required.

## Conclusion
This project demonstrates the use of Machine Learning for Fake News Detection. Although XGBoost achieved the highest temporal test accuracy, the Reuters feature analysis highlighted an important generalization concern. The findings show why model evaluation should consider more than accuracy alone.

## Author
MS Data Science Project
