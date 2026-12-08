
import json
import re
from pathlib import Path

# Dataset location
dataset_path = Path("data/locomo/locomo10.json")

# Check file
if not dataset_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {dataset_path}"
    )

# Load JSON
with dataset_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

print("=" * 50)
print("       LOCOMO DATASET VERIFICATION")
print("=" * 50)

print("\nDataset loaded successfully!")
print("Total conversations:", len(data))

# Inspect first conversation
sample = data[0]

print("\nSample ID:", sample.get("sample_id"))

conversation = sample.get("conversation", {})

print("\nSpeaker A:", conversation.get("speaker_a"))
print("Speaker B:", conversation.get("speaker_b"))

# Find session keys
sessions = []

for key in conversation.keys():
    match = re.fullmatch(r"session_(\d+)", key)
    if match:
        sessions.append((int(match.group(1)), key))

sessions.sort()

print("\nTotal sessions:", len(sessions))

total_turns = 0

for session_number, session_key in sessions:
    turns = conversation[session_key]
    date_key = session_key + "_date_time"

    total_turns += len(turns)

    print("\nSession:", session_key)
    print("Date:", conversation.get(date_key))
    print("Turns:", len(turns))

    if turns:
        print("First turn:", turns[0])

print("\nTotal turns in first conversation:", total_turns)

# Inspect QA data
qa = sample.get("qa", [])

print("\nQA pairs in first conversation:", len(qa))

if qa:
    print("\nSample Question:", qa[0].get("question"))
    print("Sample Answer:", qa[0].get("answer"))
    print("Category:", qa[0].get("category"))
    print("Evidence:", qa[0].get("evidence"))

print("\n" + "=" * 50)
print("       VERIFICATION COMPLETED")
print("=" * 50)
