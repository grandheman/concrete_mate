# Skill: Build Data Pipelines for AI Agents

Create data processing pipelines using NumPy and Pandas to prepare, transform, and analyze data for AI agent workloads.

## When to Use
- User needs to process CSV, JSON, or SQL data for agent consumption
- User wants data cleaning, transformation, or analysis pipelines
- User asks about NumPy, Pandas, or data preprocessing
- User needs to create data summaries or reports for agents to use
- User wants to build ETL pipelines feeding into AI systems

## Instructions

### 1. NumPy Fundamentals for Agent Data

```python
import numpy as np

# Array creation
arr = np.array([1, 2, 3, 4, 5])
matrix = np.array([[1, 2], [3, 4], [5, 6]])
zeros = np.zeros((3, 4))
ones = np.ones((2, 3))
randoms = np.random.randn(100)  # 100 random normal values

# Vectorized operations (no loops needed)
prices = np.array([10.5, 20.3, 15.7, 8.2, 25.0])
tax_rate = 0.08
prices_with_tax = prices * (1 + tax_rate)  # Element-wise

# Broadcasting: arrays of different shapes
scores = np.array([[85, 90, 78], [92, 88, 95]])  # 2 students, 3 tests
weights = np.array([0.3, 0.3, 0.4])  # Test weights
weighted_avg = np.sum(scores * weights, axis=1)  # Per-student average

# Statistics
mean = np.mean(prices)
std = np.std(prices)
median = np.median(prices)
variance = np.var(prices)

# Linear algebra
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
product = A @ B  # Matrix multiplication
inverse = np.linalg.inv(A)
determinant = np.linalg.det(A)

# Useful for embeddings
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
```

### 2. Pandas Data Loading and Exploration

```python
import pandas as pd

# Loading data
df_csv = pd.read_csv("data.csv")
df_json = pd.read_json("data.json")
df_sql = pd.read_sql("SELECT * FROM users", connection)
df_excel = pd.read_excel("data.xlsx", sheet_name="Sheet1")

# Quick exploration
print(df_csv.shape)          # (rows, columns)
print(df_csv.dtypes)         # Column types
print(df_csv.describe())     # Statistical summary
print(df_csv.info())         # Memory usage and nulls
print(df_csv.head(10))       # First 10 rows
print(df_csv.isnull().sum()) # Null counts per column
```

### 3. Data Cleaning Pipeline

```python
def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standard data cleaning pipeline."""
    cleaned = df.copy()

    # Remove duplicates
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    print(f"Removed {before - len(cleaned)} duplicate rows")

    # Handle missing values
    # Strategy 1: Drop rows with too many nulls
    threshold = len(cleaned.columns) * 0.5  # At least 50% non-null
    cleaned = cleaned.dropna(thresh=int(threshold))

    # Strategy 2: Fill numeric columns with median
    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    # Strategy 3: Fill categorical columns with mode
    cat_cols = cleaned.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])

    # Standardize string columns
    for col in cat_cols:
        cleaned[col] = cleaned[col].str.strip().str.lower()

    return cleaned
```

### 4. Data Transformation for Agent Context

```python
def prepare_data_summary(df: pd.DataFrame, max_rows: int = 20) -> str:
    """Convert a DataFrame into a text summary suitable for LLM context."""
    lines = []

    # Schema
    lines.append("## Dataset Schema")
    for col in df.columns:
        dtype = df[col].dtype
        nulls = df[col].isnull().sum()
        unique = df[col].nunique()
        lines.append(f"- {col} ({dtype}): {unique} unique values, {nulls} nulls")

    # Statistics for numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        lines.append("\n## Numeric Statistics")
        stats = numeric_df.describe().to_string()
        lines.append(stats)

    # Sample rows
    lines.append(f"\n## Sample Data (first {min(max_rows, len(df))} rows)")
    lines.append(df.head(max_rows).to_string(index=False))

    # Value counts for categorical columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    if len(cat_cols) > 0:
        lines.append("\n## Category Distributions")
        for col in cat_cols[:5]:  # Limit to first 5 categorical columns
            top_values = df[col].value_counts().head(10).to_string()
            lines.append(f"\n### {col}")
            lines.append(top_values)

    return "\n".join(lines)


def dataframe_to_agent_tool(df: pd.DataFrame) -> dict:
    """Convert DataFrame to a dict format suitable for agent tool returns."""
    return {
        "columns": list(df.columns),
        "rows": df.head(100).to_dict(orient="records"),
        "total_rows": len(df),
        "shape": list(df.shape),
    }
```

### 5. Aggregation and Analysis

```python
def analyze_sales_data(df: pd.DataFrame) -> dict:
    """Example analysis pipeline for sales data."""
    results = {}

    # Group by category
    by_category = df.groupby("category").agg(
        total_revenue=("revenue", "sum"),
        avg_price=("price", "mean"),
        order_count=("order_id", "count"),
    ).sort_values("total_revenue", ascending=False)
    results["by_category"] = by_category.to_dict(orient="index")

    # Time series analysis
    df["date"] = pd.to_datetime(df["date"])
    monthly = df.set_index("date").resample("ME")["revenue"].sum()
    results["monthly_revenue"] = monthly.to_dict()

    # Pivot table
    pivot = pd.pivot_table(
        df,
        values="revenue",
        index="category",
        columns="region",
        aggfunc="sum",
        fill_value=0,
    )
    results["category_by_region"] = pivot.to_dict()

    return results
```

### 6. Data Visualization for Reports

```python
import matplotlib.pyplot as plt


def create_analysis_charts(df: pd.DataFrame, output_dir: str = "charts"):
    """Generate standard analysis charts."""
    from pathlib import Path
    Path(output_dir).mkdir(exist_ok=True)

    # Bar chart: top categories
    fig, ax = plt.subplots(figsize=(10, 6))
    top = df.groupby("category")["revenue"].sum().sort_values(ascending=False).head(10)
    top.plot(kind="bar", ax=ax, color="dodgerblue")
    ax.set_title("Revenue by Category")
    ax.set_ylabel("Revenue ($)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/revenue_by_category.png", dpi=150)
    plt.close()

    # Line chart: trend over time
    fig, ax = plt.subplots(figsize=(12, 6))
    df["date"] = pd.to_datetime(df["date"])
    daily = df.set_index("date")["revenue"].resample("D").sum()
    daily.plot(ax=ax, color="dodgerblue")
    ax.set_title("Daily Revenue Trend")
    ax.set_ylabel("Revenue ($)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/revenue_trend.png", dpi=150)
    plt.close()

    # Histogram: price distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    df["price"].hist(bins=30, ax=ax, color="dodgerblue", edgecolor="white")
    ax.set_title("Price Distribution")
    ax.set_xlabel("Price ($)")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/price_distribution.png", dpi=150)
    plt.close()
```

### 7. ETL Pipeline Class

```python
class DataPipeline:
    """Reusable ETL pipeline for agent data preparation."""

    def __init__(self):
        self.steps: list[tuple[str, callable]] = []

    def add_step(self, name: str, fn: callable):
        self.steps.append((name, fn))
        return self  # Allow chaining

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for name, fn in self.steps:
            print(f"Running step: {name}")
            result = fn(result)
            print(f"  Shape after: {result.shape}")
        return result


# Usage
pipeline = DataPipeline()
pipeline.add_step("clean", clean_dataframe)
pipeline.add_step("filter", lambda df: df[df["revenue"] > 0])
pipeline.add_step("add_margins", lambda df: df.assign(margin=df["revenue"] - df["cost"]))
pipeline.add_step("sort", lambda df: df.sort_values("revenue", ascending=False))

processed = pipeline.run(raw_df)
summary = prepare_data_summary(processed)
```

### 8. Dependencies

```toml
[project]
dependencies = [
    "numpy>=1.26",
    "pandas>=2.2",
    "matplotlib>=3.9",
    "openpyxl>=3.1",  # For Excel support
]
```

### Best Practices

- **Vectorize with NumPy**: Avoid Python loops for numerical operations — use array operations instead.
- **Copy before mutating**: Always use `df.copy()` before modifying DataFrames to avoid side effects.
- **Chunk large files**: Use `pd.read_csv("big.csv", chunksize=10000)` for files that don't fit in memory.
- **Type awareness**: Check `df.dtypes` early — mistyped columns cause subtle bugs.
- **Summarize for LLMs**: Don't pass entire DataFrames to LLMs — create text summaries with key statistics.
- **Save intermediate results**: Write pipeline outputs to CSV/Parquet at each stage for debugging.
