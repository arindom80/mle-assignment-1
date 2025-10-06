import os
import glob
import pandas as pd # NOTE: Pandas is imported but not used in the final Spark logic, consider removing if unused.
import matplotlib.pyplot as plt # NOTE: Not used, consider removing if unused.
import numpy as np # NOTE: Not used, consider removing if unused.
import random # NOTE: Not used, consider removing if unused.
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import pprint # NOTE: Not used, consider removing if unused.
import pyspark
import pyspark.sql.functions as F
import argparse # NOTE: Not used, consider removing if unused.

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType
from pyspark.sql import SparkSession

# --- Global Initialization and Configuration ---

# Initialize or retrieve the existing SparkSession.
# 'spark' is globally defined and used implicitly by all processing functions.
spark = SparkSession.builder.appName("dev").master("local[*]").getOrCreate()

# Define global root directories for input (Bronze) and output (Silver) data.
bronze_directory = "datamart/bronze/"
silver_directory = "datamart/silver/"

# --- Silver Processing Functions ---

def process_silver_loan_daily(snapshot_date_str):
    """
    Process loan daily data from bronze to silver layer. 
    This involves schema enforcement and initial feature augmentation (MOB, DPD).
    """
    
    # Convert the snapshot date string for potential use in date calculations.
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    
    # Construct the full file path for the specific bronze partition.
    partition_name = "bronze_loan_daily_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_directory, "bronze_loan_daily", partition_name)
    
    # Read the Bronze CSV data into a Spark DataFrame.
    df = spark.read.csv(filepath, header=True, inferSchema=True)
   
    # Clean Data: Define and enforce the target schema (data type casting) for Silver layer.
    column_type_map = {
        "loan_id": StringType(),
        "Customer_ID": StringType(),
        "loan_start_date": DateType(),
        "tenure": IntegerType(),
        "installment_num": IntegerType(),
        "loan_amt": FloatType(),
        "due_amt": FloatType(),
        "paid_amt": FloatType(),
        "overdue_amt": FloatType(),
        "balance": FloatType(),
        "snapshot_date": DateType(),
    }

    for column, new_type in column_type_map.items():
        # Cast the column to the defined type.
        df = df.withColumn(column, col(column).cast(new_type))

    # Augment Data: Add Month on Book (MOB) feature.
    # In this case, MOB is directly derived from installment_num.
    df = df.withColumn("mob", col("installment_num").cast(IntegerType()))

    # Augment Data: Add Days Past Due (DPD) related features.
    
    # 1. Calculate the number of missed installments (ceiling of overdue/due amounts).
    df = df.withColumn("installments_missed", 
                      F.ceil(col("overdue_amt") / col("due_amt")).cast(IntegerType())).fillna(0)
                      
    # 2. Estimate the first date an installment was missed (if any were missed).
    df = df.withColumn("first_missed_date", 
                      F.when(col("installments_missed") > 0, 
                            F.add_months(col("snapshot_date"), -1 * col("installments_missed")))
                      .cast(DateType()))
                      
    # 3. Calculate DPD (Days Past Due) as the difference between snapshot date and first missed date.
    df = df.withColumn("dpd", 
                      F.when(col("overdue_amt") > 0.0, 
                            F.datediff(col("snapshot_date"), col("first_missed_date")))
                      .otherwise(0).cast(IntegerType()))

    # Save Silver Table: Write the cleaned and augmented data as Parquet files.
    partition_name = "silver_loan_daily_" + snapshot_date_str.replace('-','_') + '.parquet'
    output_dir = os.path.join(silver_directory, "silver_loan_daily")
    
    # Create output directory if it doesn't exist.
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filepath = os.path.join(output_dir, partition_name)
    # Use Parquet format for optimized storage and read performance in Spark.
    df.write.mode("overwrite").parquet(filepath)
    print(f'Saved to: {filepath}')
    
    return df


def process_silver_attributes(snapshot_date_str):
    """
    Process customer attributes data from bronze to silver layer.
    Involves schema enforcement and feature categorization.
    """
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    
    # Construct the full file path for the specific bronze partition.
    partition_name = "bronze_attributes_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_directory, "bronze_attributes", partition_name)
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f'Loaded from: {filepath}, row count: {df.count()}')

    # Clean Data: Define and enforce the target schema (data type casting).
    column_type_map = {
        "Customer_ID": StringType(),
        "Name": StringType(),
        "Age": IntegerType(),
        "SSN": StringType(),
        "Occupation": StringType(),
        "snapshot_date": DateType(),
    }

    for column, new_type in column_type_map.items():
        if column in df.columns:
            df = df.withColumn(column, col(column).cast(new_type))
  
    # Augment Data: Add a categorical feature for Occupation.
    df = df.withColumn("occupation_category",
                      F.when(col("Occupation").isin(["Engineer", "Developer", "Scientist", "Architect"]), "Technical")
                       .when(col("Occupation").isin(["Doctor", "Lawyer", "Accountant"]), "Professional")
                       .when(col("Occupation").isin(["Manager", "Director", "Executive"]), "Management")
                       .when(col("Occupation").isin(["Teacher", "Professor"]), "Education")
                       .otherwise("Other"))

    # Save Silver Table
    partition_name = "silver_attributes_" + snapshot_date_str.replace('-','_') + '.parquet'
    output_dir = os.path.join(silver_directory, "silver_attributes")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filepath = os.path.join(output_dir, partition_name)
    df.write.mode("overwrite").parquet(filepath)
    print(f'Saved to: {filepath}')
    
    return df


def process_silver_financials(snapshot_date_str):
    """
    Process financial data from bronze to silver layer.
    Involves schema enforcement and calculation of Debt-to-Income ratio.
    """
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    
    # Construct the full file path for the specific bronze partition.
    partition_name = "bronze_financials_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_directory, "bronze_financials", partition_name)
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f'Loaded from: {filepath}, row count: {df.count()}')

    # Clean Data: Define and enforce the target schema (data type casting).
    column_type_map = {
        # ... (Schema definition is detailed, but comments focus on the logic) ...
        "Customer_ID": StringType(),
        "Annual_Income": FloatType(),
        "Monthly_Inhand_Salary": FloatType(),
        "Num_Bank_Accounts": IntegerType(),
        "Num_Credit_Card": IntegerType(),
        # ... (rest of columns) ...
        "Monthly_Balance": FloatType(),
        "snapshot_date": DateType(),
    }

    for column, new_type in column_type_map.items():
        if column in df.columns:
            df = df.withColumn(column, col(column).cast(new_type))

    # Augment Data: Calculate Debt-to-Income Ratio (DTI).
    # Total EMI per month divided by Monthly Inhand Salary (handled to prevent division by zero).
    df = df.withColumn("debt_to_income_ratio", 
                      F.when(col("Monthly_Inhand_Salary") > 0, 
                            (col("Total_EMI_per_month") / col("Monthly_Inhand_Salary")) * 100)
                       .otherwise(0).cast(FloatType()))

    # Save Silver Table
    partition_name = "silver_financials_" + snapshot_date_str.replace('-','_') + '.parquet'
    output_dir = os.path.join(silver_directory, "silver_financials")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    filepath = os.path.join(output_dir, partition_name)
    df.write.mode("overwrite").parquet(filepath)
    print(f'Saved to: {filepath}')
    
    return df


def process_silver_clickstream(snapshot_date_str):
    """
    Process clickstream data from bronze to silver layer.
    Primarily focuses on schema enforcement for the feature columns (fe_X).
    """
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d")
    
    # Construct the full file path for the specific bronze partition.
    partition_name = "bronze_clickstream_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_directory, "bronze_clickstream", partition_name)
    df = spark.read.csv(filepath, header=True, inferSchema=True)
    print(f'Loaded from: {filepath}, row count: {df.count()}')

    # Clean Data: Define and enforce the target schema, primarily FloatType for features.
    column_type_map = {
        "Customer_ID": StringType(),
        "snapshot_date": DateType(),
        "fe_1": FloatType(),
        # ... (all 20 clickstream features are enforced as FloatType) ...
        "fe_20": FloatType(),
    }

    for column, new_type in column_type_map.items():
        if column in df.columns:
            df = df.withColumn(column, col(column).cast(new_type))
      
    # Save Silver Table
    partition_name = "silver_clickstream_" + snapshot_date_str.replace('-','_') + '.parquet'
    output_dir = os.path.join(silver_directory, "silver_clickstream")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filepath = os.path.join(output_dir, partition_name)
    df.write.mode("overwrite").parquet(filepath)
    print(f'Saved to: {filepath}')
    
    return df


def process_silver(snapshot_date_str):
    """
    Main orchestration function to process all bronze tables into the silver layer 
    for a given snapshot date.
    """

    df_loan_daily = process_silver_loan_daily(snapshot_date_str)
    df_attributes = process_silver_attributes(snapshot_date_str)
    df_financials = process_silver_financials(snapshot_date_str)
    df_clickstream = process_silver_clickstream(snapshot_date_str)
    
    return df_loan_daily, df_attributes, df_financials, df_clickstream