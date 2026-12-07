"""
ISM2411 Capstone — Finance Analysis
Author: Nolan Lyle
Date:   12/6/2026

Business Questions:
  1. Which industries make the bank money, and which lose it?
  2. Which regions have the most loans?
  3. How many loans defaulted and what was the average credit score?

AI Disclosure: AI was used for breaking down the meaning of code, explaining what everything means in simple terms, and helping identify code errors.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
# Identify impossible numerical values before cleaning
print(df.describe())
# There are multiple quality compromises in the data:
# - 30 Missing dates
# - 91 Missing credit scores
# - 128 missing regions
# - Typos in industry names, duplicate records, unusually high employee counts, and loan amounts and profits stored as strings.
# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names, easier to understand
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse application_date - convert incorrect dates to NaT.
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce") # Converts valid dates and replaces invalid dates with NaT. This helps the business make the data more accurate.
# Drop rows that are missing application_date to filter them out of research.
df = df.dropna(subset=["application_date"])

# remove "$" and ",", from loan_amount and profit
# convert both to floats for math, this way the program can calculate correctly
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)
# Keep negative profit values because they are necessary for financial accuracy in documentation.
# Check data for numerical columns
print(df.describe())
# Remove impossible values that describe() reveals
# Reason: 9999 is unusually high compared to other obvservations and represents a placeholder for missing data.
df = df[df["employees"] != 9999]

# Fill missing credit_score with median as it is less sensitive to extreme values. 
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())
# Label missing regions as Unknown because we can retain loan records without falsely assuming a region.
df["region"] = df["region"].fillna("Unknown")
# Fix category typos: case and spaces first, then the misspellings that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
# Remove duplicates so that the same loan isn't counted twice.
df = df.drop_duplicates()
print("Clean shape:", df.shape)

print(df.isnull().sum()) # Check for missing values
print(df.duplicated().sum()) # Check for duplicates
print(df["industry"].value_counts()) # Confirm spelling corrections
print(df.dtypes) # Check column types
# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Shows the month and quarter in which each loan application was submitted
df["month"] = df["application_date"].dt.month # get month from date
df["quarter"] = df["application_date"].dt.quarter # get quarter from date


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTotal loan amounts by region:")
print(df.groupby("region")["loan_amount"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industries make the bank money, and which lose it?
# --- Analysis Code ---
industry_profit = df.groupby("industry")["profit"].sum().sort_values(ascending=False) # total profit by industry.
print("\nTotal profit by industry:") # displays the overview in the terminal.
print(industry_profit) # displays the numbers stored in industry_profit.
# --- Chart Code ---
plt.figure(figsize=(10,6)) # plt.figure starts a new chart, figsize sets the size to 10 inches wide and 6 inches tall.
plt.barh(industry_profit.index, industry_profit.values) # plt.barh creates a horizontal bar chart, the two values are the x and y axes respectively.
plt.title("Total Profit by Industry") # Creates chart title at the top
plt.xlabel("Total Profit (Millions of $)") # x-axis label
plt.ylabel("Industry") # y-axis label
plt.axvline(0, color="black") # adds a black vertical line at 0
plt.gca().invert_yaxis() # puts highest profit at top
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"${x/1000000:.0f}M")) # formats x-axis as $M instead of scientific notation
plt.tight_layout() # adjusts layout to prevent overlap
plt.savefig("charts/industry_profit.png", dpi=150, bbox_inches="tight") # saves chart to file
plt.show() # shows the chart
# Technology had the greatest total profit at approximately $1.92 million, whereas Restaurants lost the most money at approximately $4.56 million.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which regions have the most loans?
# --- Analysis Code ---
region_loans = df["region"].value_counts() # count loans per region
print("\nNumber of loans by region:") # displays overview in terminal
print(region_loans) # displays the numbers stored in region_loans
# --- Chart Code ---
plt.figure(figsize=(10,6)) # creates a new chart, then sets it to 10 inches wide and 6 tall
plt.bar(region_loans.index, region_loans.values) # creates bar chart, values the x and y values respectively.
plt.title("Number of Loans by Region") # chart title
plt.xlabel("Region") # x-axis label
plt.ylabel("Number of Loans") # y-axis label
plt.tight_layout() # adjust layout
plt.savefig("charts/region_loans.png", dpi=150, bbox_inches="tight") # save chart
plt.show() # show chart
# The region with the most loans is Tampa Bay, at 1407, followed by South Florida at 1396.
# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# How many loans defaulted and what was the average credit score?
# --- Analysis Code ---
defaulted_loans = df[df["loan_status"] =="Default"] # Filters out loans that were not defaulted.
default_count = len(defaulted_loans) # Counts the number of defaulted loans.
average_credit_score = defaulted_loans["credit_score"].mean() # calculates average credit score.
print("\nNumber of defaulted loans:") # Displays "number of defaulted loans" in the terminal.
print(default_count) # prints the count
print("\nAverage credit score of defaulted loans:") # Prints "Average credit score of defaulted loans:" in the terminal
print(round(average_credit_score, 2)) # prints the average credit score to two decimal places.
# --- Chart Code ---
loan_status_counts = df["loan_status"].value_counts() # Selects loan status column that counts how many times each status appears and sorts from highest to lowest.
plt.figure(figsize=(10,6)) # Creates a new chart that is 10 inches wide and 6 inches tall.
plt.bar(loan_status_counts.index, loan_status_counts.values) # creates bar chart, values the x and y axis respectively.
plt.title("Number of Loans by Status") # Adds title to chart.
plt.xlabel("Loan Status") # x-axis label.
plt.ylabel("Number of Loans") # y-axis label..
plt.text(
    0.98, 0.95, # Determines where the text box appears in percentages, 98% across and 95% up.
    f"Defaulted Loans: {default_count}\n" # Inserts calculated number of defaulted loans, then starts a new line.
    f"Average Default Credit Score: {average_credit_score:.2f}", # Inserts average credit score, formatted to two decimals.
    transform=plt.gca().transAxes, # plt.gca() gets current axes, .transAxes converts to axes coords.
    horizontalalignment="right", # align text to right
    verticalalignment="top", # align text to top
    bbox=dict(facecolor="white", edgecolor="black") # adds box around text
)
plt.tight_layout() # adjust layout
plt.savefig("charts/loan_defaults.png", dpi=150, bbox_inches="tight") # save chart
plt.show() # show chart
# 512 loans defaulted, and the average credit score of defaulted loans is 659.57.
# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
# Export cleaned dataset without overwriting the original CSV
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")