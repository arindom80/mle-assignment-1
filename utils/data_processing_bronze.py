import os
from datetime import datetime
import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType
from pyspark.sql import SparkSession

# --- Global Initialization and Configuration ---

# Initialize or retrieve the existing SparkSession.
# This 'spark' object is defined in the global scope and is implicitly accessible 
# by all processing functions.
spark = SparkSession.builder.appName("dev").master("local[*]").getOrCreate()

# Define the global root directory for saving Bronze data. 
# This variable is available to all functions, removing the need to pass it as an argument.
bronze_directory = "datamart/bronze/"


def process_bronze_loan_daily(snapshot_date_str):
    """
    Processes the raw loan daily data, filters it by snapshot date, 
    and saves the resulting 'bronze' DataFrame to a specified directory.
    
    Args:
        snapshot_date_str (str): The date string (YYYY-MM-DD) used for filtering.
    """

    # Convert the date string parameter to a date object for filtering the DataFrame.
    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d").date()
    csv_file_path = "data/lms_loan_daily.csv"

    # Define the specific output path using the global bronze_directory variable.
    bronze_loan_daily_path = os.path.join(bronze_directory, "bronze_loan_daily")
    
    # Create the output directory if it does not exist.
    if not os.path.exists(bronze_loan_daily_path):
        os.makedirs(bronze_loan_daily_path)

    # Ingest data (simulated from a local CSV) and filter for the specified snapshot date.
    df = spark.read.csv(csv_file_path, header=True, inferSchema=True).filter(col('snapshot_date') == snapshot_date)
    print(snapshot_date_str + ' row count:', df.count())

    # --- Save Bronze Table to Datamart ---
    
    # Construct the file name using the snapshot date for partitioning/identification.
    partition_name = "bronze_loan_daily_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_loan_daily_path, partition_name)
    
    # NOTE: Converting to Pandas and writing a single CSV is only suitable for small, 
    #       local testing. In production, use df.write.parquet(...) 
    #       for distributed, partitioned saving.
    df.toPandas().to_csv(filepath, index=False)
    print('saved to:', filepath)

    return df

def process_bronze_clickstream(snapshot_date_str):
    """
    Processes the raw clickstream data, filters it by snapshot date, 
    and saves the resulting 'bronze' DataFrame.
    """

    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d").date()
    csv_file_path = "data/feature_clickstream.csv"
    
    # Define and create the output directory using the global bronze_directory.
    bronze_clickstream_path = os.path.join(bronze_directory, "bronze_clickstream")
    if not os.path.exists(bronze_clickstream_path):
        os.makedirs(bronze_clickstream_path)

    # Ingest data and filter by snapshot_date.
    df = spark.read.csv(csv_file_path, header=True, inferSchema=True).filter(col('snapshot_date') == snapshot_date)
    print(snapshot_date_str + ' row count:', df.count())

    # Save bronze table to datamart
    partition_name = "bronze_clickstream_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_clickstream_path, partition_name)
    
    # Write the filtered data (small dataset assumption).
    df.toPandas().to_csv(filepath, index=False)
    print('saved to:', filepath)

    return df

def process_bronze_attributes(snapshot_date_str):
    """
    Processes the raw attributes data, filters it by snapshot date, 
    and saves the resulting 'bronze' DataFrame.
    """

    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d").date()
    csv_file_path = "data/features_attributes.csv"
    
    # Define and create the output directory using the global bronze_directory.
    bronze_attributes_path = os.path.join(bronze_directory, "bronze_attributes")
    if not os.path.exists(bronze_attributes_path):
        os.makedirs(bronze_attributes_path)

    # Ingest data and filter by snapshot_date.
    df = spark.read.csv(csv_file_path, header=True, inferSchema=True).filter(col('snapshot_date') == snapshot_date)
    print(snapshot_date_str + ' row count:', df.count())

    # Save bronze table to datamart
    partition_name = "bronze_attributes_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_attributes_path, partition_name)
    
    # Write the filtered data.
    df.toPandas().to_csv(filepath, index=False)
    print('saved to:', filepath)

    return df

def process_bronze_financials(snapshot_date_str):
    """
    Processes the raw financials data, filters it by snapshot date, 
    and saves the resulting 'bronze' DataFrame.
    """

    snapshot_date = datetime.strptime(snapshot_date_str, "%Y-%m-%d").date()
    csv_file_path = "data/features_financials.csv"
    
    # Define and create the output directory using the global bronze_directory.
    bronze_financials_path = os.path.join(bronze_directory, "bronze_financials")
    if not os.path.exists(bronze_financials_path):
        os.makedirs(bronze_financials_path)

    # Ingest data and filter by snapshot_date.
    df = spark.read.csv(csv_file_path, header=True, inferSchema=True).filter(col('snapshot_date') == snapshot_date)
    print(snapshot_date_str + ' row count:', df.count())

    # Save bronze table to datamart
    partition_name = "bronze_financials_" + snapshot_date_str.replace('-','_') + '.csv'
    filepath = os.path.join(bronze_financials_path, partition_name)
    
    # Write the filtered data.
    df.toPandas().to_csv(filepath, index=False)
    print('saved to:', filepath)

    return df

def process_bronze(snapshot_date_str):
    """
    Main orchestration function to run all individual bronze-level processing functions.
    
    Args:
        snapshot_date_str (str): The date string to process.

    Returns:
        tuple: A tuple containing the four resulting Spark DataFrames.
    """

    # Call each child function sequentially to process different data sources.
    loan_daily_df = process_bronze_loan_daily(snapshot_date_str)
    clickstream_df = process_bronze_clickstream(snapshot_date_str)
    attributes_df = process_bronze_attributes(snapshot_date_str)
    financials_df = process_bronze_financials(snapshot_date_str)

    # Return all processed DataFrames for potential further use in the pipeline.
    return (loan_daily_df, clickstream_df, attributes_df, financials_df)