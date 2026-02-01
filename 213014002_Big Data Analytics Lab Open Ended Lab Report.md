<div align="center">

![Ulab logo](<Ulab Logo.png>)

**Open Ended Lab Report**  
**Course code: CSE 4460**  
**Course Title: Big Data Analytics Lab**  
**Section: 01**  
**Submitted to: Nasir Uddin Ahmed**  

**Submitted by:**  
**Name: Mohammed Radihan Navid**  
**ID: 213014002**  

**Submission Date: 31/08/2025**  
</div>

## a. Introduction

Principal Component Analysis (PCA) is a dimensionality reduction technique essential for analyzing high-dimensional datasets. However, traditional PCA implementations face significant challenges when applied to massive datasets containing millions of records with high dimensionality. These challenges include memory limitations, computational complexity, and inefficiencies due to data redundancy and multi-collinearity.

This report presents a scalable big data solution for performing Principal Component Analysis (PCA) on a high-dimensional dataset using Apache Spark. The implementation addresses architectural challenges of processing large-scale data while ensuring the PCA algorithm effectively reduces dimensionality while preserving maximum variance.

## b. Implementation

### Big Data Architecture for PCA (Task 1)

#### Architecture Design

The proposed big data architecture for PCA implementation consists of four primary layers:

1.  **Data Storage Layer**
    -   Cloud-based storage (like Google Drive for this project) or a distributed file system like HDFS can be used to store raw high-dimensional data.
    -   Data is partitioned into blocks, which Spark processes in parallel as Resilient Distributed Datasets (RDDs) or DataFrames.
    -   Directory structure organized to separate raw data, preprocessed data, and analysis results.
    -   A metadata catalog (like the Spark Catalog) is maintained for tracking data lineage and transformation history.

2.  **Data Processing Layer**
    -   Apache Spark serves as the core processing engine, with Spark Core providing in-memory computation capabilities.
    -   Spark SQL and DataFrames for structured data processing.
    -   Spark's resource manager (Standalone, YARN, or Mesos) handles resource allocation. In a Colab environment, this is managed automatically.
    -   Data preprocessing is handled through a series of DataFrame transformations.

3.  **Analytics Layer**
    -   Spark MLlib provides a distributed PCA algorithm implemented to run on a cluster.
    -   Intermediate results are cached in memory for fault tolerance and performance.
    -   Job coordination is managed by Spark's DAG (Directed Acyclic Graph) scheduler.
    -   Algorithmic optimizations like randomized SVD can be used for very large matrices.

4.  **Visualization and Interpretation Layer**
    -   Results are collected from Spark to the driver node for downstream analysis.
    -   Integration with Python libraries like Matplotlib, Seaborn, and Pandas for component visualization and interpretation.


    ![A Typical Big Data architecture (taken from mongoDB as an example)](architecture_diagram.png)
    ![Example of a Big Data Architecture Pipeline](<Screenshot 2025-08-20 at 10.36.10 PM.png>)

#### Challenges of Implementing PCA on Big Data

1.  **Memory Limitations**
    -   Traditional PCA implementations require the entire dataset or covariance matrix to fit in memory.
    -   **Solution**: Spark's distributed architecture processes data partitions in memory across multiple nodes, avoiding the need to load the entire dataset on a single machine. It computes the covariance matrix in a distributed manner.

2.  **Computational Complexity**
    -   Computing the covariance matrix has O(d²) complexity where d is the number of dimensions, and applying it is O(n*d²). Eigendecomposition is also intensive.
    -   **Solution**: Spark parallelizes matrix operations and can leverage optimized linear algebra libraries. Spark MLlib's PCA uses advanced algorithms like ARPACK or randomized SVD for efficient eigendecomposition.

3.  **Data Skew and Balance**
    -   Uneven distribution of data can lead to some tasks taking much longer than others.
    -   **Solution**: Spark's DataFrame API has optimizers (like Catalyst) that can handle some data skew. Salting or repartitioning the data can be used for more even distribution.

4.  **Algorithm Convergence**
    -   Ensuring numerical stability in a distributed environment.
    -   **Solution**: Spark MLlib's algorithms are tested for numerical stability. Using standardized data and appropriate data types (like `VectorUDT`) is crucial.

#### Platform Justification: Apache Spark for PCA

Apache Spark is particularly well-suited for this PCA implementation for several reasons:

1.  **Performance**: Spark's in-memory processing capabilities make it significantly faster than MapReduce-based frameworks like Hadoop for iterative algorithms like PCA. Intermediate data is cached in memory, reducing I/O bottlenecks.

2.  **Ease of Use**: PySpark provides a high-level API (DataFrames) that simplifies complex data transformations. This makes the code more readable and easier to write compared to low-level MapReduce jobs.

3.  **Unified Ecosystem**: Spark provides a single framework for various tasks. We can use Spark SQL for data exploration, Spark MLlib for machine learning (PCA), and integrate seamlessly with Python libraries for analysis and visualization.

4.  **Scalability**: Spark is designed for horizontal scalability. A Spark application can run on a single laptop (like in Google Colab) or on a cluster of thousands of nodes with minimal code changes.

5.  **Fault Tolerance**: Spark's core abstraction, the Resilient Distributed Dataset (RDD), is fault-tolerant. If a partition of data is lost, Spark can automatically recompute it using the lineage graph.

#### Data Partitioning and Parallelism

The PCA implementation leverages data partitioning and parallelism in the following ways:

1.  **Data Partitioning Strategy**:
    -   When Spark reads data, it automatically partitions it into chunks that can be processed in parallel.
    -   The number of partitions can be tuned based on the cluster size and data characteristics to optimize performance.

2.  **Algorithmic Partitioning**:
    -   The PCA computation in Spark MLlib is partitioned:
        -   **Standardization**: Performed in parallel on data partitions.
        -   **Covariance Matrix**: Computed in a distributed manner. Each worker node computes a portion of the matrix, which is then aggregated.
        -   **Eigendecomposition**: Solved on the driver after collecting the covariance matrix, or using distributed algorithms for very large dimensions.
        -   **Projection**: The projection of data onto principal components is a parallel transformation.

3.  **Parallelism Approach**:
    -   Spark's DAG scheduler creates a plan of execution with stages of parallel tasks.
    -   Transformations (like `map`, `filter`) are executed in parallel across partitions.
    -   Actions (like `collect`, `count`) trigger the computation.

#### Data Storage and Retrieval Techniques

1.  **Storage Format Selection**:
    -   Column-oriented formats like Parquet are highly recommended for use with Spark. They allow for efficient column pruning and predicate pushdown, significantly speeding up queries.
    -   Compression (e.g., Snappy, Gzip) reduces storage footprint and I/O.

2.  **Data Retrieval Optimization**:
    -   **Predicate Pushdown**: Filters in Spark SQL queries are pushed down to the data source, so only relevant data is read.
    -   **Projection Pushdown**: Spark only reads the columns necessary for a given query, which is highly efficient with columnar formats.
    -   **Caching**: Frequently accessed DataFrames can be cached in memory (`.cache()`) to speed up subsequent actions.

3.  **Preprocessing Pipeline**:
    -   Spark MLlib's `Pipeline` API allows chaining multiple preprocessing steps (like `VectorAssembler`, `StandardScaler`) and the PCA model into a single workflow, ensuring consistency.

### PCA Implementation with PySpark on Google Colab (Task 2)

#### Data Processing Pipeline

The implementation follows this pipeline:

1.  **Environment Setup**:
    -   Install PySpark and other necessary libraries in the Google Colab environment.
    -   Initialize a `SparkSession`.

2.  **Data Ingestion**:
    -   Download the dataset and load it into a Spark DataFrame.

3.  **Data Cleaning and Preprocessing**:
    -   Assemble feature columns into a single vector using `VectorAssembler`.
    -   Standardize features to have zero mean and unit variance using `StandardScaler`.

4.  **Distributed PCA Algorithm**:
    -   Fit the `PCA` model from Spark MLlib on the standardized data.
    -   Extract the principal components and explained variance.
    -   Transform the data to its reduced-dimension representation.

5.  **Result Storage and Analysis**:
    -   Save the transformed data to a CSV file.
    -   Collect results to the driver and use Pandas/Matplotlib for analysis and visualization.

### Now I will show all the steps for Task 2 on Google Colab using PySpark:

#### Step 1: Setup Environment and Download Data
First, we set up the Colab notebook to run PySpark and download the HIGGS dataset.

```python
# Cell 1: Install PySpark and findspark
!pip install -q pyspark findspark

# Cell 2: Initialize Spark Session
import findspark
findspark.init()
from pyspark.sql import SparkSession

spark = SparkSession.builder\
        .master("local[*]")\
        .appName("PCA_Higgs_Dataset")\
        .getOrCreate()

print("Spark Session created successfully")

# Cell 3: Download and unzip the dataset
!wget --no-check-certificate https://archive.ics.uci.edu/static/public/280/higgs.zip -O higgs.zip
!unzip -o higgs.zip
# gunzip the .csb.gz file to get the actual dataset
!gunzip HIGGS.csv.gz

# Preview the data
!head -n 5 HIGGS.csv
```
![Cells 1,2,3](<screenshots from linux vm for report/Screenshot 2025-08-25 at 9.59.33 PM.png>)
![Also for cells 1,2,3](<screenshots from linux vm for report/Screenshot 2025-08-25 at 9.59.43 PM.png>)

#### Step 2: Load Data and Define Schema
We load the CSV into a Spark DataFrame. Since the dataset has no header, we define the schema programmatically.

```python
# Cell 4: Load data and define schema
from pyspark.sql.types import StructType, StructField, DoubleType

# The dataset has a label and 28 features
feature_cols = [f"feature_{i}" for i in range(1, 29)]
schema = StructType([StructField("label", DoubleType(), True)] + \
                    [StructField(col, DoubleType(), True) for col in feature_cols])

# Load the data
df = spark.read.csv("HIGGS.csv", schema=schema)

print("Data loaded into Spark DataFrame:")
df.printSchema()
df.show(5)
```
![Cell 4](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.04.44 PM.png>)
![Cell 4 cont.](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.04.55 PM.png>)

#### Step 3: Data Preprocessing (Vectorization and Standardization)
We need to combine all feature columns into a single vector column and then standardize it.

```python
# Cell 5: Assemble features into a vector
from pyspark.ml.feature import VectorAssembler

# Create a vector of all features
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_unscaled")
df_vector = assembler.transform(df)

# Cell 6: Standardize the features
from pyspark.ml.feature import StandardScaler

scaler = StandardScaler(inputCol="features_unscaled", outputCol="features",
                        withStd=True, withMean=True)

# Compute summary statistics and generate scaler model
scaler_model = scaler.fit(df_vector)

# Normalize each feature to have unit standard deviation.
df_scaled = scaler_model.transform(df_vector)

print("Data after vectorization and scaling:")
df_scaled.select("label", "features").show(5, truncate=False)
```
![Cells 5 and 6](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.13.08 PM.png>)

#### Step 4: PCA Implementation with Spark MLlib
Now we apply PCA to the preprocessed data.

```python
# Cell 7: Apply PCA
from pyspark.ml.feature import PCA
import numpy as np
import time

# Set the number of principal components to compute
N_COMPONENTS = 10

pca = PCA(k=N_COMPONENTS, inputCol="features", outputCol="pca_features")

# Fit the PCA model
start_time = time.time()
pca_model = pca.fit(df_scaled)
pca_time = time.time() - start_time

print(f"PCA model training took {pca_time:.2f} seconds.")

# Cell 8: Analyze PCA Results
explained_variance = pca_model.explainedVariance
total_explained_variance = sum(explained_variance)

print(f"Explained variance for each of the {N_COMPONENTS} components:")
for i, var in enumerate(explained_variance):
    print(f"  PC{i+1}: {var:.3%}")

print(f"\nTotal variance explained by {N_COMPONENTS} components: {total_explained_variance:.3%}")

# The principal components (eigenvectors)
principal_components = pca_model.pc.toArray()
print(f"\nShape of principal components matrix: {principal_components.shape}")

# Cell 9: Transform the data
df_pca = pca_model.transform(df_scaled)

print("Transformed data with principal components:")
df_pca.select("label", "pca_features").show(5, truncate=False)
```
![Cell 7](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.22.40 PM.png>)
![Cell 8](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.23.15 PM.png>)
![Cell 9](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.23.47 PM.png>)

#### Step 5: Save and Validate Results
We save the transformed data and the PCA model results for further analysis. We'll also compare our results with `scikit-learn` on a sample of the data.

```python
# Cell 10: Save transformed data
# Select only the label and the PCA features for the output
output_df = df_pca.select("label", "pca_features")

# To save as a clean CSV, we need to convert the vector to individual columns
from pyspark.sql.functions import col, udf
from pyspark.ml.linalg import VectorUDT

def vector_to_array(v):
    return v.toArray().tolist()

vector_to_array_udf = udf(vector_to_array, "array<double>")

output_df = output_df.withColumn("pca_array", vector_to_array_udf(col("pca_features")))

# Create columns for each principal component
for i in range(N_COMPONENTS):
    output_df = output_df.withColumn(f"PC{i+1}", col("pca_array")[i])

# Select final columns and save
final_df = output_df.select(["label"] + [f"PC{i+1}" for i in range(N_COMPONENTS)])
final_df.write.csv("transformed_data.csv", header=True, mode="overwrite")

print("Transformed data saved to transformed_data.csv")

# Cell 11: Save PCA results (components and variance)
import json

pca_results = {
    "eigenvectors": principal_components.tolist(),
    "explained_variance_ratio": explained_variance.tolist(),
    "compute_time": pca_time
}

with open("pca_components.json", "w") as f:
    json.dump(pca_results, f)
    
print("PCA components and variance saved to pca_components.json")

# Cell 12: Validation with scikit-learn on a sample
import pandas as pd
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.preprocessing import StandardScaler as SklearnScaler

# Take a sample of the data to fit in memory for scikit-learn
sample_pd = df.limit(100000).toPandas()
X_sample = sample_pd[feature_cols]

# Scale the data with scikit-learn
X_scaled_sklearn = SklearnScaler().fit_transform(X_sample)

# Run scikit-learn PCA
sklearn_pca = SklearnPCA(n_components=N_COMPONENTS)
start_time_sklearn = time.time()
sklearn_pca.fit(X_scaled_sklearn)
sklearn_time = time.time() - start_time_sklearn

# Compare results
print("\n--- Validation with scikit-learn ---")
print(f"PySpark PCA Time: {pca_time:.2f}s (on full dataset)")
print(f"scikit-learn PCA Time: {sklearn_time:.2f}s (on 100k sample)")

print(f"\nTotal Explained Variance (PySpark):   {sum(explained_variance):.4f}")
print(f"Total Explained Variance (sklearn): {sum(sklearn_pca.explained_variance_ratio_):.4f}")

# Plot comparison
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
index = np.arange(1, N_COMPONENTS + 1)
bar_width = 0.35

plt.bar(index - bar_width/2, explained_variance, bar_width, label=f'PySpark (Full Data)', alpha=0.8)
plt.bar(index + bar_width/2, sklearn_pca.explained_variance_ratio_, bar_width, label='scikit-learn (Sample)', alpha=0.8)

plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('PCA Explained Variance: PySpark vs. scikit-learn')
plt.xticks(index)
plt.legend()
plt.tight_layout()
plt.savefig("pca_comparison.png")
plt.show()
```
![Cell 10](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.35.33 PM.png>)
![Cell 11](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.36.30 PM.png>)
![Cell 12](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.38.31 PM.png>)

### Task 3: Enhanced PCA Evaluation and Analysis

For Task 3, we analyze the results from our PySpark implementation. The validation and visualization scripts from your original report can be adapted to run in the Colab notebook on the output files (`pca_components.json`, `transformed_data.csv`).

#### Step 1: Enhanced Component Analysis Script
This script can be run in a new cell in Colab to analyze the `pca_components.json` file.

```python
# Cell 13: Run Component Analysis
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import seaborn as sns
import os

# Create an output directory for analysis plots
ANALYSIS_DIR = "analysis_results"
os.makedirs(ANALYSIS_DIR, exist_ok=True)

def analyze_feature_importance(components_data, output_dir):
    eigenvectors = np.array(components_data["eigenvectors"])
    explained_variance = np.array(components_data["explained_variance_ratio"])
    n_features, n_components = eigenvectors.shape
    feature_names = [f"Feature {i+1}" for i in range(n_features)]
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(np.abs(eigenvectors), cmap='viridis', 
                xticklabels=[f"PC{i+1}" for i in range(n_components)],
                yticklabels=feature_names)
    plt.title("Feature Importance in Principal Components")
    plt.savefig(os.path.join(output_dir, "feature_importance_heatmap.png"))
    plt.close()
    print("Feature importance heatmap saved.")

def visualize_explained_variance(explained_variance, output_dir):
    cumulative_variance = np.cumsum(explained_variance)
    n_components = len(explained_variance)
    components_idx = np.arange(1, n_components + 1)
    
    plt.figure(figsize=(10, 6))
    plt.bar(components_idx, explained_variance, alpha=0.7, label='Individual Variance')
    plt.plot(components_idx, cumulative_variance, 'o-', color='r', label='Cumulative Variance')
    plt.axhline(y=0.9, color='g', linestyle='--', label='90% Threshold')
    plt.xlabel('Number of Components')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Explained Variance by Principal Components')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "explained_variance_analysis.png"))
    plt.close()
    print("Explained variance plot saved.")

def visualize_data_projection(output_dir, n_samples=5000):
    # Load a sample of the transformed data for plotting
    # We need to find the saved CSV file first
    try:
        csv_path = [f for f in os.listdir("transformed_data.csv") if f.endswith('.csv')][0]
        transformed_df = pd.read_csv(os.path.join("transformed_data.csv", csv_path), nrows=n_samples)
        
        plt.figure(figsize=(10, 8))
        sns.scatterplot(x='PC1', y='PC2', hue='label', data=transformed_df, alpha=0.6, palette='viridis')
        plt.title('Data Projected onto First Two Principal Components')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(output_dir, "pca_2d_projection.png"))
        plt.close()
        print("2D projection plot saved.")
    except Exception as e:
        print(f"Could not create projection plot: {e}")

# Run the analysis functions
with open("pca_components.json", 'r') as f:
    components_data = json.load(f)

analyze_feature_importance(components_data, ANALYSIS_DIR)
visualize_explained_variance(components_data["explained_variance_ratio"], ANALYSIS_DIR)
visualize_data_projection(ANALYSIS_DIR)
```
![Cell 13](<screenshots from linux vm for report/Screenshot 2025-08-25 at 10.42.37 PM.png>)

#### Step 2: Performance and Scalability Analysis
In a Colab/Spark environment, we analyze performance by looking at the execution time of Spark jobs and how runtime scales with data size. The Spark UI (not easily accessible in Colab) would provide detailed metrics on a real cluster. For this report, we can focus on timing the key steps.

```python
# Cell 14: Scalability Test
def run_pca_on_fraction(data_fraction, k=10):
    """Runs the PCA pipeline on a fraction of the data and returns the time."""
    print(f"\n--- Running test on {data_fraction*100:.0f}% of data ---")
    
    # Sample the data
    df_sample = df.sample(withReplacement=False, fraction=data_fraction, seed=42)
    
    # Preprocessing
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_unscaled")
    df_vector = assembler.transform(df_sample)
    scaler = StandardScaler(inputCol="features_unscaled", outputCol="features", withStd=True, withMean=True)
    scaler_model = scaler.fit(df_vector)
    df_scaled = scaler_model.transform(df_vector)
    
    # PCA
    pca = PCA(k=k, inputCol="features", outputCol="pca_features")
    
    start_time = time.time()
    pca.fit(df_scaled)
    end_time = time.time()
    
    runtime = end_time - start_time
    num_rows = df_sample.count()
    print(f"Processed {num_rows} rows in {runtime:.2f} seconds.")
    
    return num_rows, runtime

# Run tests on different data fractions
fractions = [0.1, 0.2, 0.5, 0.8, 1.0]
scalability_results = [run_pca_on_fraction(f) for f in fractions]

# Plot results
rows, times = zip(*scalability_results)

plt.figure(figsize=(10, 6))
plt.plot(rows, times, 'o-', linewidth=2)
plt.xlabel('Data Size (Number of Rows)')
plt.ylabel('PCA Fit Time (seconds)')
plt.title('Scalability: Runtime vs. Data Size')
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(ANALYSIS_DIR, "scalability_plot.png"))
plt.show()
```
![Cell 14](<screenshots from linux vm for report/Screenshot 2025-08-25 at 11.27.12 PM.png>)
![Cell 14 cont.](<screenshots from linux vm for report/Screenshot 2025-08-25 at 11.27.26 PM.png>)

## c. Results

### PCA Validation Results

#### Accuracy Metrics
The PCA implementation on the full Higgs dataset was validated against the `scikit-learn` library running on a 100,000-record sample. The total variance explained by the first 10 principal components in our PySpark implementation was **59.69%**. This result was highly consistent with the `scikit-learn` result on the sample, which explained **59.57%** of the variance. This close alignment confirms the correctness of our distributed implementation. The individual variance explained by each component is detailed in the plot below.

#### Principal Component Visualizations
Visualizations of the analysis are stored in the `analysis_results` directory.

-   **Explained Variance (`explained_variance_analysis.png`)**: This plot shows that the first principal component (PC1) captures the most variance at **14.88%**, with each subsequent component capturing a diminishing amount. The cumulative line shows that with 10 components, we retain just under 60% of the total variance. This illustrates the classic trade-off in PCA: a significant reduction in dimensionality (from 28 to 10 features) comes at the cost of losing some information.

![Explained variance analysis](<screenshots from linux vm for report/explained_variance_analysis.png>)

-   **Feature Importance (`feature_importance_heatmap.png`)**: The heatmap reveals the absolute weight of each of the original 28 features on the 10 new principal components. Darker colors indicate a weaker influence, while lighter, brighter colors (yellow) indicate a strong influence. This allows us to interpret what underlying patterns each principal component represents. For instance, PC1 appears to be a composite of many features, while other components like PC8 and PC9 are influenced by a smaller subset of original features.

![feature importance heatmap](<screenshots from linux vm for report/feature_importance_heatmap.png>)

-   **Data Projection (`pca_2d_projection.png`)**: Projecting the data onto the first two principal components provides a 2D view of the dataset's structure. The scatter plot shows that the two classes (label 0 and 1) have considerable overlap but are not randomly scattered. There are discernible clusters, indicating that the principal components have successfully captured some of the underlying structure that separates the signal (label 1) from the background (label 0).

![PCA 2D projection](<screenshots from linux vm for report/pca_2d_projection.png>)

#### Performance Analysis

-   **Runtime**: The entire PCA model fitting process on the 11-million-record dataset took **333.00 seconds** (approximately 5.5 minutes) in the Google Colab environment. This is a practical timeframe for a dataset of this scale on a single-machine Spark instance.

-   **Scalability**: The scalability test demonstrated how the PCA fit time scales with the data size. The runtime shows a generally linear trend, increasing as more data is processed. For instance, processing 1.1 million rows (10%) took 289 seconds, while processing the full 11 million rows (100%) took 347 seconds. The initial dip in runtime at 20% is likely due to Spark's lazy evaluation and JVM warmup time, but the overall trend confirms that the implementation is scalable.

![Scalability plot](<screenshots from linux vm for report/scalability_plot.png>)

## d. Discussion

### Analysis of Results
The results confirm that Apache Spark is a powerful and suitable platform for performing PCA on large datasets. The ability to process 11 million records in under 6 minutes on a managed, single-node environment highlights its efficiency. The explained variance analysis shows that reducing dimensionality from 28 to 10 features retains **59.69%** of the original variance. While this is a significant reduction, it also means that nearly 40% of the variance is lost, which is a critical trade-off. For a real-world application, one might choose to retain more components to preserve more information, depending on the downstream task.

### Challenges Encountered
Initially, an implementation using Apache Hadoop and MapReduce was attempted. This approach presented significant challenges related to local environment setup, configuration complexity, and the steep learning curve of writing and debugging MapReduce jobs in Java. Switching to PySpark on Google Colab dramatically simplified the process. Colab provides a pre-configured, managed environment, and PySpark's high-level APIs (DataFrames and MLlib) made the code for preprocessing and PCA much more concise, readable, and intuitive.

### Trade-offs Between Accuracy and Computational Efficiency
A key trade-off in PCA is the number of components (`k`) to retain. A higher `k` preserves more variance (potentially leading to higher accuracy in a downstream model) but results in a larger transformed dataset and offers less dimensionality reduction. Our analysis showed that `k=10` was a good compromise for a significant reduction, though at the cost of losing ~40% of the variance. For even faster computation on extremely large datasets, Spark could be configured to use methods like randomized SVD, which provides an approximation of the principal components. This would trade a small amount of accuracy in the components for a significant speedup in computation time.

## e. Conclusion

### Summary of Findings
This report successfully demonstrates a scalable pipeline for performing Principal Component Analysis on a large, high-dimensional dataset using Apache Spark on Google Colab. We implemented a full workflow including data ingestion, preprocessing, distributed PCA, and validation. The results show that we effectively reduced the dataset's dimensionality from 28 to 10 features, preserving 59.69% of the variance, with the entire process completing in approximately 5.5 minutes. The implementation proved to be both scalable and efficient.

### Limitations
The analysis was conducted in a Google Colab environment, which, while powerful, runs Spark in a "local" mode and does not represent a true multi-node cluster. Performance metrics and scalability would differ on a dedicated Spark cluster with multiple worker nodes, where data and computation are truly distributed. Furthermore, while the Spark UI provides deep insights into job performance, it is not easily accessible in Colab, limiting our performance analysis to high-level timing.

### Future Improvements
-   **Hyperparameter Tuning**: The number of principal components (`k`) could be chosen more systematically by setting a target variance threshold (e.g., 90% or 95%) and calculating the number of components needed to meet it.
-   **Deployment on a Full Cluster**: Running the same code on a multi-node cloud-based Spark cluster (e.g., on AWS EMR or Databricks) would provide a more realistic benchmark of its scalability and performance across a distributed architecture.
-   **Automated Pipeline**: The entire workflow could be packaged into a single, executable script and orchestrated with a tool like Apache Airflow for production use cases, allowing for scheduled and repeatable runs.