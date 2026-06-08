import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


TARGET_COLUMN = "Aggregate rating"


def add_line(lines, text=""):
    lines.append(str(text))


def choose_features(data):
    feature_columns = []
    skip_words = ["id", "name", "address", "url", "locality verbose", "rating text", "rating color"]

    for column in data.columns:
        lower_name = column.lower()

        if column == TARGET_COLUMN:
            continue
        if any(word in lower_name for word in skip_words):
            continue
        if data[column].nunique(dropna=True) <= 1:
            continue
        if data[column].dtype == "object" and data[column].nunique(dropna=True) > len(data) * 0.80:
            continue

        feature_columns.append(column)

    return feature_columns


def get_feature_names(preprocessor, numeric_columns, categorical_columns):
    names = list(numeric_columns)

    if len(categorical_columns) > 0:
        encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
        names.extend(encoder.get_feature_names_out(categorical_columns))

    return np.array(names)


def main():
    folder = os.path.dirname(__file__)
    dataset_path = os.path.join(folder, "Dataset.csv")
    output_path = os.path.join(folder, "output.txt")
    graph_path = os.path.join(folder, "rating_prediction_graph.png")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Dataset.csv was not found in the same folder as task1.py")

    data = pd.read_csv(dataset_path)
    print("Dataset loaded")

    required_columns = [TARGET_COLUMN, "City", "Price range"]
    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Required column missing from Dataset.csv: {column}")

    original_rows = data.shape[0]
    original_columns = data.shape[1]
    missing_values = data.isnull().sum()
    duplicate_rows = data.duplicated().sum()
    data = data.drop_duplicates()

    ratings = data[TARGET_COLUMN]
    rating_min = ratings.min()
    rating_max = ratings.max()
    rating_mean = ratings.mean()
    rating_median = ratings.median()

    top_cities = data["City"].value_counts().head(10)
    price_rating_average = data.groupby("Price range")[TARGET_COLUMN].mean().sort_index()
    price_restaurant_count = data.groupby("Price range").size().sort_index()

    numeric_data = data.select_dtypes(include=[np.number])
    correlations = numeric_data.corr()[TARGET_COLUMN].drop(TARGET_COLUMN).dropna()
    strongest_correlations = correlations.reindex(correlations.abs().sort_values(ascending=False).index).head(10)

    model_data = data.dropna(subset=[TARGET_COLUMN])
    feature_columns = choose_features(model_data)
    if len(feature_columns) == 0:
        raise ValueError("No usable feature columns were found for model training")

    X = model_data[feature_columns]
    y = model_data[TARGET_COLUMN]

    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_steps = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_steps = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_steps, numeric_columns),
        ("categorical", categorical_steps, categorical_columns)
    ])

    linear_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])

    tree_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeRegressor(max_depth=8, min_samples_split=10, min_samples_leaf=5, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    linear_model.fit(X_train, y_train)
    linear_predictions = linear_model.predict(X_test)
    linear_mse = mean_squared_error(y_test, linear_predictions)
    linear_r2 = r2_score(y_test, linear_predictions)

    tree_model.fit(X_train, y_train)
    tree_predictions = tree_model.predict(X_test)
    tree_mse = mean_squared_error(y_test, tree_predictions)
    tree_r2 = r2_score(y_test, tree_predictions)

    if tree_r2 > linear_r2:
        best_model_name = "Decision Tree Regressor"
        best_model = tree_model
        best_predictions = tree_predictions
    else:
        best_model_name = "Linear Regression"
        best_model = linear_model
        best_predictions = linear_predictions

    feature_names = get_feature_names(
        best_model.named_steps["preprocessor"], numeric_columns, categorical_columns
    )

    trained_model = best_model.named_steps["model"]
    if best_model_name == "Decision Tree Regressor":
        importance_values = trained_model.feature_importances_
    else:
        importance_values = np.abs(trained_model.coef_)

    feature_importance = pd.Series(importance_values, index=feature_names)
    top_features = feature_importance.sort_values(ascending=False).head(10)

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, best_predictions, alpha=0.6)
    plt.xlabel("Actual Rating")
    plt.ylabel("Predicted Rating")
    plt.title("Actual Rating vs Predicted Rating")
    plt.tight_layout()
    plt.savefig(graph_path)
    plt.close()

    lines = []
    add_line(lines, "Dataset Overview")
    add_line(lines, "----------------")
    add_line(lines, f"Rows: {original_rows}")
    add_line(lines, f"Columns: {original_columns}")
    add_line(lines, "Missing values:")
    for column, count in missing_values.items():
        add_line(lines, f"{column}: {int(count)}")
    add_line(lines, f"Duplicate rows removed: {int(duplicate_rows)}")

    add_line(lines)
    add_line(lines, "Exploratory Analysis Findings")
    add_line(lines, "-----------------------------")
    add_line(lines, "Rating statistics:")
    add_line(lines, f"Minimum rating: {rating_min:.4f}")
    add_line(lines, f"Maximum rating: {rating_max:.4f}")
    add_line(lines, f"Mean rating: {rating_mean:.4f}")
    add_line(lines, f"Median rating: {rating_median:.4f}")

    add_line(lines)
    add_line(lines, "Top cities:")
    for city, count in top_cities.items():
        add_line(lines, f"{city}: {int(count)}")

    add_line(lines)
    add_line(lines, "Average rating by price range:")
    for price_range, avg_rating in price_rating_average.items():
        add_line(lines, f"Price range {price_range}: {avg_rating:.4f}")

    add_line(lines)
    add_line(lines, "Restaurant count by price range:")
    for price_range, count in price_restaurant_count.items():
        add_line(lines, f"Price range {price_range}: {int(count)}")

    add_line(lines)
    add_line(lines, "Strongest correlations:")
    for column, value in strongest_correlations.items():
        add_line(lines, f"{column}: {value:.4f}")

    add_line(lines)
    add_line(lines, "Machine Learning Results")
    add_line(lines, "------------------------")
    add_line(lines, f"Linear Regression MSE: {linear_mse:.4f}")
    add_line(lines, f"Linear Regression R2 Score: {linear_r2:.4f}")
    add_line(lines, f"Decision Tree MSE: {tree_mse:.4f}")
    add_line(lines, f"Decision Tree R2 Score: {tree_r2:.4f}")

    add_line(lines)
    add_line(lines, "Best Performing Model")
    add_line(lines, "---------------------")
    add_line(lines, best_model_name)

    add_line(lines)
    add_line(lines, "Most Influential Features")
    add_line(lines, "-------------------------")
    for feature, importance in top_features.items():
        add_line(lines, f"{feature}: {importance:.4f}")

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("Model training completed")
    print("Results saved")


if __name__ == "__main__":
    main()
