import pandas as pd

# --------------------------------------------------------
# 1. LOAD THE NEW DATASETS USING ABSOLUTE FILE PATHS
# --------------------------------------------------------

df_missing = pd.read_excel(
    r"data_missing_with_name_missing.xlsx"
)

df_transform = pd.read_excel(
    r"data_transform_new.xlsx"
)

print("\n==== ORIGINAL DATA WITH MISSING VALUES ====\n")
print(df_missing)

# --------------------------------------------------------
# 2. CHECK MISSING VALUES
# --------------------------------------------------------

print("\n==== CHECK MISSING VALUES (True = Missing) ====\n")
print(df_missing.isnull())

# --------------------------------------------------------
# 3. REMOVE MISSING VALUES
# --------------------------------------------------------

df_drop = df_missing.dropna()
print("\n==== AFTER DROPPING MISSING VALUES ====\n")
print(df_drop)

# --------------------------------------------------------
# 4. FILL MISSING VALUES
# --------------------------------------------------------

df_fill = df_missing.fillna({
    "Name": "Unknown",
    "Maths": 0,
    "Science": 0,
    "English": 0
})

print("\n==== AFTER FILLING MISSING VALUES ====\n")
print(df_fill)

# --------------------------------------------------------
# 5. SORTING DATA FROM data_transform_new.xlsx
# --------------------------------------------------------

df_sorted = df_transform.sort_values(by="TotalMarks", ascending=False)
print("\n==== SORTED DATA (High → Low Marks) ====\n")
print(df_sorted)

# --------------------------------------------------------
# 6. FILTERING DATA (Marks > 80)
# --------------------------------------------------------

df_filter = df_transform[df_transform["TotalMarks"] > 80]
print("\n==== FILTERED DATA (Marks > 80) ====\n")
print(df_filter)

# --------------------------------------------------------
# 7. RENAMING COLUMNS
# --------------------------------------------------------

df_renamed = df_transform.rename(columns={"TotalMarks": "Score"})
print("\n==== RENAMED COLUMN (TotalMarks → Score) ====\n")
print(df_renamed)

# --------------------------------------------------------
# 8. GROUPING + AGGREGATION
# --------------------------------------------------------

sample_group = pd.DataFrame({
    "Class": ["A", "A", "B", "B", "C"],
    "Marks": [85, 90, 78, 82, 88]
})

grouped = sample_group.groupby("Class")["Marks"].mean()
print("\n==== GROUPED AVERAGE MARKS ====\n")
print(grouped)

# --------------------------------------------------------
# 9. MERGING DATAFRAMES (Example)
# --------------------------------------------------------

students = pd.DataFrame({"ID": [1, 2, 3], "Name": ["Aarav", "Aditi", "Rohit"]})
marks = pd.DataFrame({"ID": [1, 2, 3], "Marks": [90, 85, 88]})

merged = pd.merge(students, marks, on="ID")
print("\n==== MERGE OUTPUT ====\n")
print(merged)

# --------------------------------------------------------
# 10. JOIN DATAFRAMES
# --------------------------------------------------------

df1 = pd.DataFrame({"Name": ["Aarav", "Aditi", "Rohit"]}, index=[1, 2, 3])
df2 = pd.DataFrame({"Marks": [90, 85, 88]}, index=[1, 2, 3])

joined = df1.join(df2)
print("\n==== JOIN OUTPUT ====\n")
print(joined)

# --------------------------------------------------------
# 11. CONCAT DATAFRAMES
# --------------------------------------------------------

df_a = pd.DataFrame({"Name": ["Aarav", "Aditi"]})
df_b = pd.DataFrame({"Name": ["Rohit", "Sneha"]})

concatenated = pd.concat([df_a, df_b])
print("\n==== CONCAT OUTPUT ====\n")
print(concatenated)

