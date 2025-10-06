import os
from datetime import datetime
import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType
from pyspark.sql import SparkSession

# --- Global Initialization and Configuration ---

# Initialize or retrieve the existing SparkSession.
# 'spark' is globally defined and used implicitly by all processing functions.
spark = SparkSession.builder.appName("dev").master("local[*]").getOrCreate()

# Define global root directories for input (Silver) and output (Gold) data.
silver_directory = "datamart/silver/"
gold_directory = "datamart/gold/"

# --- Gold Layer Processing: Label Store ---

def process_label_store(snapshot_date_str, dpd=30, mob=6):
    """
    Creates the label store for model training from the processed loan daily data.
    The label defines 'default' based on Days Past Due (DPD) at a specific Month on Book (MOB).

    Args:
        snapshot_date_str (str): The date string to process.
        dpd (int): The DPD threshold (e.g., 30+ DPD = 1).
        mob (int): The Month on Book (MOB) at which to define the label.
    """

    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    # Construct file path to load the specific Silver partition.
    partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = os.path.join(silver_directory, "silver_loan_daily", partition_name)
    df = spark.read.parquet(filepath)
    print(f'Loaded from: {filepath}, row count: {df.count()}')

    # Filter data to only include loans that have reached the target Month on Book (MOB).
    df = df.filter(col("mob") == mob)

    # Create the binary label: 1 if DPD is greater than or equal to the threshold, 0 otherwise.
    df = df.withColumn("label", F.when(col("dpd") >= dpd, 1).otherwise(0).cast(IntegerType()))
    # Store the label definition in the table for tracking/documentation.
    df = df.withColumn("label_def", F.lit(f"{dpd}dpd_{mob}mob").cast(StringType()))

    # Select only the required columns for the final label store.
    df = df.select("loan_id", "Customer_ID", "label", "label_def", "snapshot_date")

    # --- Save Label Store ---
    partition_name = "label_store_" + snapshot_date_str.replace('-','_') + '.parquet'
    output_dir = os.path.join(gold_directory, "label_store")
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, partition_name)
    df.write.mode("overwrite").parquet(filepath)
    print(f'Saved to: {filepath}')

    return df


# --- Gold Layer Processing: Feature Store ---

def process_feature_store(snapshot_date_str):
    """
    Creates a unified feature store by joining all relevant Silver tables 
    (loan, attributes, financials, clickstream) into a single wide table for modeling.
    """

    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")

    # --- Load all Silver tables for the snapshot date ---

    # Load loan daily
    partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = os.path.join(silver_directory, "silver_loan_daily", partition_name)
    df_loan = spark.read.parquet(filepath)
    print(f'Loaded loan_daily from: {filepath}, row count: {df_loan.count()}')

    # Load attributes
    partition_name = "silver_attributes_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = os.path.join(silver_directory, "silver_attributes", partition_name)
    df_attributes = spark.read.parquet(filepath)
    print(f'Loaded attributes from: {filepath}, row count: {df_attributes.count()}')

    # Load financials
    partition_name = "silver_financials_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = os.path.join(silver_directory, "silver_financials", partition_name)
    df_financials = spark.read.parquet(filepath)
    print(f'Loaded financials from: {filepath}, row count: {df_financials.count()}')

    # Load clickstream
    partition_name = "silver_clickstream_" + snapshot_date_str.replace('-','_') + '.parquet'
    filepath = os.path.join(silver_directory, "silver_clickstream", partition_name)
    df_clickstream = spark.read.parquet(filepath)
    print(f'Loaded clickstream from: {filepath}, row count: {df_clickstream.count()}')

    # --- Select Features and Rename for Clarity ---

    # Features from Loan Daily table (Loan-specific features)
    df_loan_features = df_loan.select(
        "loan_id",
        "Customer_ID",
        "loan_start_date",
        "tenure",
        "installment_num",
        "loan_amt",
        "due_amt",
        "paid_amt",
        "overdue_amt",
        "balance",
        "mob",
        "dpd",
        "snapshot_date"
    )

    # Features from Attributes table (Customer demographic features)
    # Alias columns for clarity in the final wide table.
    df_attributes_features = df_attributes.select(
        "Customer_ID",
        col("Age").alias("customer_age"),
        col("Occupation").alias("customer_occupation"),
        "occupation_category"
    )

    # Features from Financials table (Customer financial features)
    df_financials_features = df_financials.select(
        "Customer_ID",
        "Annual_Income",
        "Monthly_Inhand_Salary",
        "Num_Bank_Accounts",
        "Num_Credit_Card",
        "Interest_Rate",
        "Num_of_Loan",
        "Delay_from_due_date",
        "Num_of_Delayed_Payment",
        "Outstanding_Debt",
        "Credit_Utilization_Ratio",
        "Total_EMI_per_month",
        "Amount_invested_monthly",
        "Monthly_Balance",
        "debt_to_income_ratio"
    )

    # Features from Clickstream table (Behavioral features)
    df_clickstream_features = df_clickstream.select(
        "Customer_ID",
        "fe_1", "fe_2", "fe_3", "fe_4", "fe_5", "fe_6", "fe_7", "fe_8", "fe_9", "fe_10",
        "fe_11", "fe_12", "fe_13", "fe_14", "fe_15", "fe_16", "fe_17", "fe_18", "fe_19", "fe_20",
    )

    # --- Join all tables on Customer_ID (preserving all loan records with a 'left' join) ---
    df_features = df_loan_features \
        .join(df_attributes_features, on="Customer_ID", how="left") \
        .join(df_financials_features, on="Customer_ID", how="left") \
        .join(df_clickstream_features, on="Customer_ID", how="left")

    print(f'Feature store created with {df_features.count()} rows and {len(df_features.columns)} columns')

    # --- Save Feature Store ---
    partition_name = "feature_store_" + snapshot_date_str.replace('-','_') + '.parquet'
    output_dir = os.path.join(gold_directory, "feature_store")
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, partition_name)
    df_features.write.mode("overwrite").parquet(filepath)
    print(f'Saved to: {filepath}')

    return df_features


def process_gold(snapshot_date_str, dpd=30, mob=6):
    """
    Main orchestration function to process all gold layer outputs: 
    the unified feature store and the binary label store.
    """
 
    df_features = process_feature_store(snapshot_date_str)
    df_labels = process_label_store(snapshot_date_str, dpd=dpd, mob=mob)

    return df_features, df_labels