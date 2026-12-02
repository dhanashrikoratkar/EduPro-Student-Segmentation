# 🎓 EduPro – Student Segmentation & Personalized Course Recommendation System

## 📌 Project Overview

EduPro is a Machine Learning-based project designed to analyze student learning behavior, identify learner segments, and generate personalized course recommendations.

The system uses unsupervised machine learning and hybrid recommendation techniques to support personalized learning experiences.

An interactive Streamlit dashboard allows users to explore learner profiles, compare segments, and generate personalized learning paths.

## 🎯 Business Objectives

- Understand student engagement and learning behavior.
- Identify distinct learner segments.
- Provide personalized course recommendations.
- Support data-driven educational decisions.
- Evaluate clustering and recommendation performance.
- Visualize learner behavior through an interactive dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Hierarchical clustering |
| Streamlit | Interactive application |
| Joblib | Model artifact storage |

## 📊 Dataset Overview

| Dataset | Records |
|---|---:|
| Learners | 3,000 |
| Courses | 60 |
| Transactions | 10,000 |
| Course Categories | 12 |
| Observation Period | 12 Months |

## ⚙️ Project Workflow

Raw Data → Data Cleaning → Exploratory Data Analysis → Feature Engineering → Clustering → Learner Segmentation → Course Recommendation → Model Evaluation → Streamlit Dashboard

## 🔍 Feature Engineering

Learner behavior was represented using features such as:

- Total Courses Enrolled
- Average Spending
- Average Course Rating
- Diversity Score
- Enrollment Frequency
- Preferred Course Category
- Preferred Course Level
- Learning Depth Index
- Age
- Gender

The processed feature matrix contained 3,000 learner profiles and 29 features.

## 🧠 Machine Learning Methodology

### K-Means Clustering

K-Means clustering was used to identify groups of learners with similar learning behavior.

Multiple cluster configurations were evaluated using the Elbow Method and Silhouette Score.

Hierarchical clustering was also used to validate the segmentation results.

## 📈 Student Segmentation Results

| Segment | Learners | Percentage |
|---|---:|---:|
| Occasional Learners | 2,546 | 84.87% |
| Highly Engaged Learners | 454 | 15.13% |

### Segment Comparison

| Metric | Occasional Learners | Highly Engaged Learners |
|---|---:|---:|
| Average Courses Enrolled | 1.54 | 13.41 |
| Average Spending | 88.65 | 93.24 |
| Average Course Rating | 3.14 | 3.11 |
| Average Diversity Score | 1.48 | 8.73 |
| Monthly Enrollment Frequency | 0.13 | 1.12 |

Highly engaged learners enrolled in more courses and explored a wider variety of course categories.

## 📊 Clustering Evaluation

| Evaluation Metric | Result |
|---|---:|
| Optimal Number of Clusters | 2 |
| K-Means Silhouette Score | 0.5142 |
| Hierarchical Clustering Silhouette Score | 0.5142 |
| Adjusted Rand Index | 1.0000 |

These results indicate moderate cluster separation and agreement between the two clustering approaches.

## 🎯 Personalized Recommendation System

The project explores multiple recommendation approaches:

- Global Popularity
- Content-Based Filtering
- Cluster-Based Popularity
- Course Rating-Based Recommendations
- Hybrid Recommendations
- Similar-Learner Recommendations

Previously enrolled courses are excluded from personalized recommendations.

## 📋 Recommendation Model Evaluation

A chronological train-test split was used to reduce data leakage.

| Evaluation Dataset | Records |
|---|---:|
| Training Transactions | 7,992 |
| Testing Transactions | 2,008 |
| Eligible Evaluation Learners | 791 |

### Model Performance Comparison

| Model | Precision@5 | Hit Rate@5 |
|---|---:|---:|
| Global Popularity | 4.32% | 19.34% |
| Content-Based | 4.42% | 20.61% |
| Cluster Popularity | 4.02% | 18.84% |
| Course Rating | 4.25% | 18.71% |
| Hybrid Model | 4.35% | 20.86% |

The hybrid model achieved the highest Hit Rate@5, while content-based filtering achieved the highest Precision@5.

Similar-learner recommendations were explored separately as an additional recommendation approach.

## ✨ Key Project Results

- 3,000 learner profiles analyzed.
- Two learner segments identified.
- 15,000 course recommendations generated.
- Five recommendations generated per learner.
- No duplicate recommendations per learner.
- Previously enrolled courses excluded.
- Five interactive dashboard pages developed.

## 📸 Dashboard Screenshots

### 1. Learner Profile Explorer

Explore individual learner profiles, learning behavior, and preferences.

![Learner Profile Explorer](screenshots/learner_profile.png)

---

### 2. Cluster Dashboard

Visualize learner segmentation, cluster distribution, and key insights.

![Cluster Dashboard](screenshots/cluster_dashboard.png)

---

### 3. Personalized Recommendations

Explore personalized course recommendations with category and level filters.

![Personalized Recommendations](screenshots/recommendations.png)

---

### 4. Segment Comparison

Compare learning behavior and engagement across learner segments.

![Segment Comparison](screenshots/segment_comparison.png)

---

### 5. Personalized Learning Path

Explore a personalized course roadmap based on recommendation rankings.

![Personalized Learning Path](screenshots/learning_path.png)

## 🚀 Installation and Setup

### Clone the repository

```bash
git clone https://github.com/dhanashrikoratkar/EduPro-Student-Segmentation.git
```

### Navigate to the project directory

```bash
cd EduPro-Student-Segmentation
```

### Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn scipy streamlit joblib
```

### Run the Streamlit application

```bash
streamlit run app.py
```

Note: The original datasets and required model artifacts must be available before running the complete application.

## 📚 Learning Outcomes

- Data cleaning and preprocessing
- Exploratory Data Analysis
- Feature engineering
- Unsupervised machine learning
- K-Means clustering
- Recommendation systems
- Model performance evaluation
- Data visualization
- Streamlit application development

## ⚠️ Project Limitations

- Some learners have limited enrollment history.
- Recommendation accuracy has room for improvement.
- Recommendations depend on available historical data.
- Learning paths do not currently consider course prerequisites.
- Real-time learner feedback is not integrated.
- The public repository requires additional data and artifacts to run the complete application.

## 🔮 Future Scope

- Real-time course recommendations
- Advanced recommendation algorithms
- User feedback integration
- Prerequisite-aware learning paths
- Privacy-safe demonstration dataset
- Cloud deployment
- Improved recommendation accuracy

## 🔒 Data Privacy

Original datasets and sensitive model artifacts are not included in this public repository.

The repository demonstrates the project methodology, source code, and dashboard functionality.

## 🎓 Internship Project

Developed as part of a Data Science and Machine Learning internship at Unified Mentor.

---

⭐ This project is part of my Data Science and Machine Learning learning journey.
