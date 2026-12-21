<div>

# CineCluster

**Intelligent Movie Recommendation System**

Personalized movie recommendations using Python and Machine Learning.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

</div>

---

## Overview

CineCluster is a personalized movie recommendation system that analyzes movie metadata, user preferences, and interaction history to generate relevant movie suggestions using content-based filtering, TF-IDF, cosine similarity, and K-Means clustering.

## Key Features

- User registration and authentication
- Personalized movie recommendations
- Genre and preference selection
- Like, dislike, and watch history
- Paginated recommendations
- TMDB movie links
- Persistent user data storage
- Password hashing

## Technologies Used

- **Python** – Application development
- **Pandas & NumPy** – Data processing
- **Scikit-learn** – Machine learning
- **TF-IDF** – Feature vectorization
- **Cosine Similarity** – Recommendation ranking
- **K-Means** – Movie clustering

## Project Structure

```text
CineCluster/
├── Data set/
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
├── main.py
├── users.txt
└── README.md
```

## Recommendation Methodology

1. **Data Preprocessing:** Clean and merge movie datasets.
2. **Feature Extraction:** Extract genres, keywords, cast, directors, and descriptions.
3. **TF-IDF Vectorization:** Convert textual features into numerical vectors.
4. **K-Means Clustering:** Group movies based on similar features.
5. **Cosine Similarity:** Rank movies according to user preferences.
6. **User Feedback:** Refine future recommendations through likes and dislikes.

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/mharoon1434/CineCluster-Movies-Recommendation-System.git
cd CineCluster-Movies-Recommendation-System
```

**2. Install dependencies**

```bash
pip install numpy pandas scikit-learn
```

**3. Download the dataset**

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

Place both CSV files inside the `Data set` folder.

**4. Run the application**

```bash
python main.py
```

## Usage

- Register a new account or log in.
- Select your preferred movie genres.
- Set popularity, rating, and release era preferences.
- Generate personalized recommendations.
- Like or dislike movies to improve future suggestions.

## Configuration

Modify the following parameters in `main.py`:

```python
NUM_CLUSTERS = 10
PAGE_SIZE = 10
MAX_RESULTS = 200
```

## Future Improvements

- Graphical user interface
- Web application
- Collaborative filtering
- TMDB API integration
- Movie posters and trailers
- Database integration

---

<div align="center">

**Developed by Muhammad Haroon**

Computer Science Student | AI & Machine Learning

[GitHub](https://github.com/mharoon1434) · [LinkedIn](https://www.linkedin.com/in/muhammad-haroon10/)

</div>
