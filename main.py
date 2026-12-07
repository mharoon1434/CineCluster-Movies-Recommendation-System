import ast
import getpass
import hashlib
import json
import os
import secrets
import webbrowser

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, "users.txt")
MOVIES_FILE = os.path.join(BASE_DIR, "Data set", "tmdb_5000_movies.csv")
CREDITS_FILE = os.path.join(BASE_DIR, "Data set", "tmdb_5000_credits.csv")
NUM_CLUSTERS = 10          # Configurable number of K-Means clusters
PAGE_SIZE = 10             # Movies shown per page
MAX_RESULTS = 200          # Size of the candidate pool per recommendation session
TMDB_URL = "https://www.themoviedb.org/movie/{}"

# Global state, loaded once at startup
MOVIES_DF = None           # Cleaned movie DataFrame (with cluster labels)
TFIDF_MATRIX = None        # TF-IDF feature matrix (one row per movie)
USERS = {}                 # All user records, keyed by username


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def clear_line():
    print()


def ask(prompt):
    """Input wrapper that strips whitespace and handles Ctrl+C gracefully."""
    try:
        return input(prompt).strip()
    except (KeyboardInterrupt, EOFError):
        print("\nExiting...")
        raise SystemExit(0)


def ask_int(prompt, low, high):
    """Keep asking until the user enters an integer in [low, high]."""
    while True:
        value = ask(prompt)
        if value.isdigit() and low <= int(value) <= high:
            return int(value)
        print(f"Please enter a number between {low} and {high}.")


def ask_yes_no(prompt):
    while True:
        value = ask(prompt + " (y/n): ").lower()
        if value in ("y", "yes"):
            return True
        if value in ("n", "no"):
            return False
        print("Please answer y or n.")


# ---------------------------------------------------------------------------
# User data storage (users.txt, JSON inside a .txt file)
# ---------------------------------------------------------------------------
def load_user_data():
    """Load users from users.txt. Creates the file if missing; recovers from corruption."""
    global USERS
    if not os.path.exists(USERS_FILE):
        USERS = {}
        save_user_data()
        return

    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
        USERS = json.loads(content) if content else {}
        if not isinstance(USERS, dict):
            raise ValueError("Top-level JSON must be an object.")
    except (json.JSONDecodeError, ValueError, OSError) as e:
        print(f"Warning: {USERS_FILE} is corrupted or unreadable ({e}).")
        # Keep a backup so no data is silently destroyed
        backup = USERS_FILE + ".corrupt.bak"
        try:
            os.replace(USERS_FILE, backup)
            print(f"The damaged file was moved to {backup}. Starting with empty user data.")
        except OSError:
            pass
        USERS = {}
        save_user_data()


def save_user_data():
    """Write all users to users.txt atomically so a crash can't corrupt it."""
    tmp_path = USERS_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(USERS, f, indent=4)
    os.replace(tmp_path, USERS_FILE)


# ---------------------------------------------------------------------------
# Password hashing (salted PBKDF2 from hashlib)
# ---------------------------------------------------------------------------
def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                 salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${digest}"


def verify_password(password, stored_hash):
    try:
        salt, _ = stored_hash.split("$", 1)
    except ValueError:
        return False
    return secrets.compare_digest(hash_password(password, salt), stored_hash)


def read_password(prompt):
    """Use getpass where supported; fall back to normal input otherwise."""
    try:
        return getpass.getpass(prompt)
    except Exception:
        return ask(prompt)


# ---------------------------------------------------------------------------
# Dataset loading and preprocessing
# ---------------------------------------------------------------------------
def parse_names(json_text, key="name", limit=None):
    """Parse a TMDB JSON-like string column and return a list of names."""
    if not isinstance(json_text, str) or not json_text.strip():
        return []
    try:
        items = ast.literal_eval(json_text)
    except (ValueError, SyntaxError):
        return []
    names = [item.get(key, "") for item in items if isinstance(item, dict)]
    names = [n.replace(" ", "") for n in names if n]   # "Science Fiction" -> "ScienceFiction"
    return names[:limit] if limit else names


def parse_director(crew_text):
    """Return the director's name from the crew column, or an empty list."""
    if not isinstance(crew_text, str) or not crew_text.strip():
        return []
    try:
        crew = ast.literal_eval(crew_text)
    except (ValueError, SyntaxError):
        return []
    for member in crew:
        if isinstance(member, dict) and member.get("job") == "Director":
            return [member.get("name", "").replace(" ", "")]
    return []


def load_datasets():
    """Load and merge the TMDB movies and credits CSV files on movie ID."""
    if not (os.path.exists(MOVIES_FILE) and os.path.exists(CREDITS_FILE)):
        print(f"Error: Dataset files '{MOVIES_FILE}' and '{CREDITS_FILE}' "
              "must be in the same folder as main.py.")
        raise SystemExit(1)

    movies = pd.read_csv(MOVIES_FILE)
    credits = pd.read_csv(CREDITS_FILE)
    # Credits file uses 'movie_id'; movies file uses 'id'. Merge on that.
    credits = credits.rename(columns={"movie_id": "id", "title": "credit_title"})
    merged = movies.merge(credits, on="id", how="inner")
    return merged


def get_all_genres(df):
    """Extract the list of unique genre names from the dataset."""
    genres = set()
    for text in df["genres"].dropna():
        for name in parse_names(text):
            genres.add(name)
    return sorted(genres)


def preprocess_movies(df):
    """Clean the merged dataframe and build a combined text feature per movie."""
    df = df.copy()

    # Handle missing values
    df["overview"] = df["overview"].fillna("")
    df["title"] = df["title"].fillna("Unknown Title")
    df["vote_average"] = df["vote_average"].fillna(0.0)
    df["popularity"] = df["popularity"].fillna(0.0)
    df["release_date"] = df["release_date"].fillna("")

    # Extract structured features from JSON-like columns
    df["genre_list"] = df["genres"].apply(parse_names)
    df["keyword_list"] = df["keywords"].apply(parse_names)
    df["cast_list"] = df["cast"].apply(lambda x: parse_names(x, limit=3))
    df["director_list"] = df["crew"].apply(parse_director)

    # Combine everything into one text string per movie.
    # Genres and cast are repeated to give them more weight in TF-IDF.
    def build_text(row):
        parts = (row["genre_list"] * 2 + row["keyword_list"]
                 + row["cast_list"] + row["director_list"] * 2
                 + [row["overview"]])
        return " ".join(parts)

    df["combined_text"] = df.apply(build_text, axis=1)

    # Year extracted for the "older vs newer" preference
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year

    df = df.reset_index(drop=True)
    return df


def train_kmeans_model(df):
    """Build TF-IDF vectors and train K-Means once. Returns (df, tfidf_matrix)."""
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(df["combined_text"])

    n_clusters = min(NUM_CLUSTERS, tfidf_matrix.shape[0])
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(tfidf_matrix)
    return df, tfidf_matrix


def initialize_system():
    """Load data, preprocess, and train the model once at application start."""
    global MOVIES_DF, TFIDF_MATRIX
    print("Loading movie dataset and training the model. This may take a moment...")
    raw = load_datasets()
    processed = preprocess_movies(raw)
    MOVIES_DF, TFIDF_MATRIX = train_kmeans_model(processed)
    print(f"Ready: {len(MOVIES_DF)} movies in {MOVIES_DF['cluster'].nunique()} clusters.\n")


def get_available_genres():
    return get_all_genres(MOVIES_DF)


# ---------------------------------------------------------------------------
# Registration and login
# ---------------------------------------------------------------------------
def register_user():
    print("\n----- REGISTER NEW ACCOUNT -----")
    name = ask("Full name: ")
    if not name:
        print("Name cannot be empty.")
        return

    username = ask("Username: ").lower()
    if not username or " " in username:
        print("Username cannot be empty or contain spaces.")
        return
    if username in USERS:
        print("That username is already taken.")
        return

    password = read_password("Password (min 6 characters): ")
    if len(password) < 6:
        print("Password must be at least 6 characters.")
        return
    confirm = read_password("Confirm password: ")
    if password != confirm:
        print("Passwords do not match.")
        return

    age_text = ask("Age (optional, press Enter to skip): ")
    age = int(age_text) if age_text.isdigit() else None

    # Create the user record. Interests are collected on first login.
    USERS[username] = {
        "name": name,
        "password_hash": hash_password(password),
        "age": age,
        "genres": [],
        "prefers_popular": None,
        "prefers_high_rated": None,
        "era_preference": None,          # "older", "newer", or "both"
        "first_login_completed": False,
        "liked_movies": [],
        "disliked_movies": [],
        "watched_movies": [],
        "interaction_history": [],
        "recommendation_history": [],
    }
    save_user_data()
    print("Account created. Please log in to continue.")


def login_user():
    print("\n----- LOGIN -----")
    username = ask("Username: ").lower()
    password = read_password("Password: ")

    record = USERS.get(username)
    if record is None or not verify_password(password, record["password_hash"]):
        print("Invalid username or password.")
        return None
    print(f"Welcome, {record['name']}!")
    return username


# ---------------------------------------------------------------------------
# Interest collection
# ---------------------------------------------------------------------------
def collect_user_interests(username):
    """Ask for genres and preferences. Used on first login and when updating."""
    user = USERS[username]
    genres = get_available_genres()

    print("\n========== SELECT YOUR INTERESTS ==========")
    for i, g in enumerate(genres, 1):
        print(f"{i:>2}. {g}")
    print("==========================================")
    print("Enter genre numbers separated by commas (example: 1,3,7).")

    while True:
        raw = ask("Your choices: ")
        try:
            picks = {int(x.strip()) for x in raw.split(",") if x.strip()}
        except ValueError:
            print("Please enter numbers only, separated by commas.")
            continue
        if picks and all(1 <= p <= len(genres) for p in picks):
            user["genres"] = [genres[p - 1] for p in sorted(picks)]
            break
        print(f"Choose at least one number between 1 and {len(genres)}.")

    user["prefers_popular"] = ask_yes_no("Do you prefer popular movies?")
    user["prefers_high_rated"] = ask_yes_no("Do you prefer highly rated movies?")
    print("Do you want older movies, newer movies, or both?")
    era_choice = ask_int("1. Older  2. Newer  3. Both: ", 1, 3)
    user["era_preference"] = {1: "older", 2: "newer", 3: "both"}[era_choice]

    user["first_login_completed"] = True
    save_user_data()
    print("Interests saved.")


# ---------------------------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------------------------
def build_user_profile(username):
    """
    Build a preference vector for the user by averaging TF-IDF vectors:
      - Positive weight for liked movies (and a boost from initial genres)
      - Negative weight for disliked movies
    Returns a 1 x n_features sparse-compatible numpy array.
    """
    user = USERS[username]
    profile = np.zeros(TFIDF_MATRIX.shape[1])

    # 1. Initial interests: movies whose genres match the user's favorites
    genre_mask = MOVIES_DF["genre_list"].apply(
        lambda gl: any(g in gl for g in user["genres"]))
    genre_idx = MOVIES_DF.index[genre_mask].tolist()
    if genre_idx:
        sample = genre_idx[:300]   # limit for speed on large genre sets
        profile += np.asarray(TFIDF_MATRIX[sample].mean(axis=0)).ravel()

    # 2. Likes add strong positive signal
    for mid in user["liked_movies"]:
        idx = MOVIES_DF.index[MOVIES_DF["id"] == mid]
        if len(idx):
            profile += 2.0 * np.asarray(TFIDF_MATRIX[idx[0]].todense()).ravel()

    # 3. Dislikes subtract signal
    for mid in user["disliked_movies"]:
        idx = MOVIES_DF.index[MOVIES_DF["id"] == mid]
        if len(idx):
            profile -= 1.5 * np.asarray(TFIDF_MATRIX[idx[0]].todense()).ravel()

    return profile


def generate_recommendations(username):
    """
    Rank candidate movies for the user:
      1. Cosine similarity between the user profile and every movie.
      2. Small bonus for matching genres, popularity, rating, and era.
      3. Exclude watched, disliked, and already-recommended movies.
    Returns a list of row indices into MOVIES_DF, best first.
    """
    user = USERS[username]
    profile = build_user_profile(username).reshape(1, -1)

    # Cosine similarity of the profile against every movie
    sims = cosine_similarity(profile, TFIDF_MATRIX).ravel()

    df = MOVIES_DF
    score = sims.copy()

    # Genre match bonus
    genre_match = df["genre_list"].apply(
        lambda gl: len(set(gl) & set(user["genres"])) / max(len(user["genres"]), 1)
    ).values
    score += 0.3 * genre_match

    # Popularity and rating as ranking factors (normalized to 0-1)
    if user["prefers_popular"]:
        pop = df["popularity"].values
        score += 0.15 * (pop / (pop.max() or 1))
    if user["prefers_high_rated"]:
        score += 0.15 * (df["vote_average"].values / 10.0)

    # Era preference
    years = df["year"].fillna(0).values
    if user["era_preference"] == "older":
        score += 0.1 * (years < 2000)
    elif user["era_preference"] == "newer":
        score += 0.1 * (years >= 2000)

    # Exclude movies the user has already interacted with
    excluded = set(user["watched_movies"]) | set(user["disliked_movies"]) \
        | set(user["liked_movies"]) | set(user["recommendation_history"])
    mask = df["id"].isin(excluded).values
    score[mask] = -np.inf

    ranked = np.argsort(-score)
    ranked = [i for i in ranked if np.isfinite(score[i])]
    return ranked[:MAX_RESULTS]


# ---------------------------------------------------------------------------
# Display and pagination
# ---------------------------------------------------------------------------
def display_movies(username, page_items, page_number, total_pages):
    """Show one page of recommendations (page_items = list of row indices)."""
    user = USERS[username]
    print("\n" + "=" * 50)
    print("             YOUR MOVIE RECOMMENDATIONS")
    print("=" * 50)
    print(f"\nUser: {user['name']}   (Page {page_number} of {total_pages})\n")

    start = (page_number - 1) * PAGE_SIZE
    for offset, row_idx in enumerate(page_items, 1):
        row = MOVIES_DF.loc[row_idx]
        number = start + offset
        overview = row["overview"] if row["overview"] else "No description available."
        if len(overview) > 160:
            overview = overview[:157] + "..."
        genres = ", ".join(row["genre_list"]) or "N/A"
        print(f"{number}. Movie: {row['title']}")
        print(f"   Genre: {genres}")
        print(f"   Rating: {row['vote_average']:.1f}")
        print(f"   Popularity: {row['popularity']:.2f}")
        print(f"   Overview: {overview}")
        print(f"   Movie Link: {TMDB_URL.format(int(row['id']))}")
        print("\n" + "-" * 50 + "\n")


def run_recommendation_session(username):
    """Run the paginated recommendation browser for one session."""
    ranked = generate_recommendations(username)
    if not ranked:
        print("\nNo recommendations are available right now. "
              "Try updating your interests or rating more movies.")
        return

    total_pages = (len(ranked) + PAGE_SIZE - 1) // PAGE_SIZE
    page = 1
    # Map shown numbers to dataset rows so Like/Dislike/View can find them
    shown = {}

    while True:
        start = (page - 1) * PAGE_SIZE
        page_items = ranked[start:start + PAGE_SIZE]
        if not page_items:
            print("No more recommendations available.")
            break

        for offset, idx in enumerate(page_items, 1):
            shown[start + offset] = idx

        display_movies(username, page_items, page, total_pages)
        print("====================================")
        print("1. Next 10 Movies")
        print("2. Previous 10 Movies")
        print("3. Like a Movie")
        print("4. Dislike a Movie")
        print("5. View Another Movie")
        print("6. Back to Dashboard")
        print("====================================")

        choice = ask_int("Choose an option: ", 1, 6)

        if choice == 1:
            if page >= total_pages:
                print("You have reached the last page of recommendations.")
            else:
                page += 1
        elif choice == 2:
            if page <= 1:
                print("You are already on the first page.")
            else:
                page -= 1
        elif choice == 3:
            like_movie(username, shown)
        elif choice == 4:
            dislike_movie(username, shown)
        elif choice == 5:
            view_movie(username, shown)
        elif choice == 6:
            break


# ---------------------------------------------------------------------------
# Feedback actions
# ---------------------------------------------------------------------------
def _lookup_movie(shown, number_text):
    """Turn a displayed number into a dataset row, or None if invalid."""
    if not number_text.isdigit() or int(number_text) not in shown:
        print("Invalid movie number. Pick a number shown on screen.")
        return None
    return shown[int(number_text)]


def like_movie(username, shown):
    user = USERS[username]
    row_idx = _lookup_movie(shown, ask("Enter the movie number to like: "))
    if row_idx is None:
        return
    row = MOVIES_DF.loc[row_idx]
    mid = int(row["id"])
    if mid in user["liked_movies"]:
        print("You already liked this movie.")
        return
    user["liked_movies"].append(mid)
    user["interaction_history"].append({
        "action": "like", "movie_id": mid,
        "genres": row["genre_list"], "cluster": int(row["cluster"]),
    })
    save_user_data()
    print(f"Liked '{row['title']}'. Future recommendations will reflect this.")


def dislike_movie(username, shown):
    user = USERS[username]
    row_idx = _lookup_movie(shown, ask("Enter the movie number to dislike: "))
    if row_idx is None:
        return
    row = MOVIES_DF.loc[row_idx]
    mid = int(row["id"])
    if mid not in user["disliked_movies"]:
        user["disliked_movies"].append(mid)
    user["interaction_history"].append({
        "action": "dislike", "movie_id": mid,
        "genres": row["genre_list"], "cluster": int(row["cluster"]),
    })
    save_user_data()
    print(f"Disliked '{row['title']}'. It will not be shown again.")


def view_movie(username, shown):
    user = USERS[username]
    row_idx = _lookup_movie(shown, ask("Enter the movie number to view: "))
    if row_idx is None:
        return
    row = MOVIES_DF.loc[row_idx]
    mid = int(row["id"])
    url = TMDB_URL.format(mid)
    print(f"Opening {url} in your browser...")
    webbrowser.open(url)
    # Viewing is recorded separately from disliking
    if mid not in user["watched_movies"]:
        user["watched_movies"].append(mid)
    user["interaction_history"].append({"action": "view", "movie_id": mid})
    save_user_data()


def _show_movie_list(title, movie_ids):
    """Print a list of movies by ID, looked up from the dataset."""
    print(f"\n----- {title} -----")
    if not movie_ids:
        print("Nothing here yet.")
        return
    for mid in movie_ids:
        match = MOVIES_DF[MOVIES_DF["id"] == mid]
        name = match.iloc[0]["title"] if len(match) else "Unknown"
        print(f"- {name} (ID {mid}) {TMDB_URL.format(mid)}")


def view_favorite_movies(username):
    _show_movie_list("YOUR FAVORITE MOVIES", USERS[username]["liked_movies"])


def view_disliked_movies(username):
    _show_movie_list("DISLIKED MOVIES", USERS[username]["disliked_movies"])


def view_watched_movies(username):
    _show_movie_list("WATCHED MOVIES", USERS[username]["watched_movies"])


def view_account_information(username):
    user = USERS[username]
    print("\n----- ACCOUNT INFORMATION -----")
    print(f"Name: {user['name']}")
    print(f"Username: {username}")
    print(f"Age: {user['age'] if user['age'] is not None else 'Not provided'}")
    print(f"Favorite genres: {', '.join(user['genres']) or 'None'}")
    print(f"Prefers popular movies: {user['prefers_popular']}")
    print(f"Prefers highly rated movies: {user['prefers_high_rated']}")
    print(f"Era preference: {user['era_preference']}")


def update_user_interests(username):
    print("\nUpdating your interests...")
    collect_user_interests(username)
    # Reset the recommendation session history so new results can appear
    USERS[username]["recommendation_history"] = []
    save_user_data()


# ---------------------------------------------------------------------------
# Dashboard and main loop
# ---------------------------------------------------------------------------
def user_dashboard(username):
    while True:
        print("\n====================================")
        print("             USER DASHBOARD")
        print("====================================")
        print("1. Get Movie Recommendations")
        print("2. View My Favorite Movies")
        print("3. View Disliked Movies")
        print("4. View Watched Movies")
        print("5. Update My Interests")
        print("6. View My Account Information")
        print("7. Logout")
        print("====================================")

        choice = ask_int("Choose an option: ", 1, 7)

        if choice == 1:
            run_recommendation_session(username)
            # Track which movies were shown so they aren't repeated next time
            save_user_data()
        elif choice == 2:
            view_favorite_movies(username)
        elif choice == 3:
            view_disliked_movies(username)
        elif choice == 4:
            view_watched_movies(username)
        elif choice == 5:
            update_user_interests(username)
        elif choice == 6:
            view_account_information(username)
        elif choice == 7:
            print("Logged out.")
            break


def main():
    load_user_data()
    initialize_system()

    while True:
        print("\n====================================")
        print("       MOVIE RECOMMENDATION SYSTEM")
        print("====================================")
        print("1. Register New Account")
        print("2. Login")
        print("3. Exit")
        print("====================================")

        choice = ask_int("Choose an option: ", 1, 3)

        if choice == 1:
            register_user()
        elif choice == 2:
            username = login_user()
            if username is None:
                continue
            user = USERS[username]
            if not user["first_login_completed"]:
                collect_user_interests(username)
            user_dashboard(username)
        elif choice == 3:
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()