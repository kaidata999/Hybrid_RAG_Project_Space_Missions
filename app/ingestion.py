import pandas as pd
import os

# ---------------------------------------------------
# Create processed folder
# ---------------------------------------------------

os.makedirs("processed", exist_ok=True)
# ---------------------------------------------------
# Load dataset
# ---------------------------------------------------
 

df = pd.read_csv("data/Space_Missions_Dataset.csv")

print("Dataset Loaded Successfully")

print(df.head())

# ---------------------------------------------------
# Fill missing values
# ---------------------------------------------------

df = df.fillna("Unknown")

# ---------------------------------------------------
# Create semantic text
# ---------------------------------------------------

def create_semantic_text(row):

    return f"""
    Mission Name: {row.get('Mission_Name', 'Unknown')}

    Agency: {row.get('Agency', 'Unknown')}

    Launch Vehicle: {row.get('Launch_Vehicle', 'Unknown')}

    Launch Site: {row.get('Launch_Site', 'Unknown')}

    Mission Type: {row.get('Mission_Type', 'Unknown')}

    Orbit Type: {row.get('Orbit_Type', 'Unknown')}

    Mission Outcome: {row.get('Mission_Outcome', 'Unknown')}

    Mission Details: {row.get('Mission_Outcome_Detail', 'Unknown')}

    Payload Name: {row.get('Payload_Name', 'Unknown')}

    Reference URL: {row.get('Reference_URL', 'Unknown')}
    """

# Create semantic_text column
# set axis = 1 is to force python read df row by row
df["semantic_text"] = df.apply(
    create_semantic_text,
    axis=1
)

print("\nsemantic_text column created successfully\n")

# ---------------------------------------------------
# Save processed dataset
# ---------------------------------------------------

output_path = "processed/space_missions_processed.csv"

df.to_csv(
    output_path,
    index=False
)

print(f"Processed dataset saved at: {output_path}")