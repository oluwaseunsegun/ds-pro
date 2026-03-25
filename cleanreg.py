

import numpy as np
import csv
import warnings
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings("ignore")



INPUT_PATH = "/Users/latej/Downloads/regr/parsed_and_scored_transactions.csv"
OUTPUT_PATH = "/Users/latej/Downloads/regr/new_transactions.csv"

# 0. Read CSV files without pandas - 
data = {
    'timestamp': [],
    'user': [],
    'txn_type': [],
    'amt': [],
    'location': [],
    'device': [],
    'user_txn_count': [],
    'anomaly_score': [],
    'anomaly': [],
    'amt_normalized': [],
}

column_names = None
with open(INPUT_PATH, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    column_names = reader.fieldnames
    for row in reader:
        for key in data.keys():
            if key in row:
                value = row[key]
                if key in ['amt', 'user_txn_count', 'anomaly_score']:
                    value = float(value) if value and value.lower() != 'nan' else np.nan
                elif key in ['anomaly']:
                    value = int(value) if value and value.lower() != 'nan' else 0
                elif value and value.lower() == 'nan':
                    value = np.nan
                data[key].append(value)

n_rows = len(data['timestamp'])
print(f"Loaded {n_rows:,} rows × {len(column_names)} columns")

# This counts the initial nulls
null_location = sum(1 for x in data['location'] if x is None or (isinstance(x, float) and np.isnan(x)))
null_device = sum(1 for x in data['device'] if x is None or (isinstance(x, float) and np.isnan(x)))
print(f"Initial nulls  — location: {null_location}, device: {null_device}")



# 1. This fixes Corrupted Location + Device fields

DEVICE_MAP = {
    "Pixel 6": "Pixel 6",
    "Pixel": "Pixel 6",
    "Samsung Galaxy S10": "Samsung Galaxy S10",
    "Samsung Galaxy": "Samsung Galaxy S10",
    "iPhone 13": "iPhone 13",
    "iPhone": "iPhone 13",
    "Xiaomi Mi 11": "Xiaomi Mi 11",
    "Xiaomi Mi": "Xiaomi Mi 11",
    "Huawei P30": "Huawei P30",
    "Huawei": "Huawei P30",
    "Nokia 3310": "Nokia 3310",
    "Nokia": "Nokia 3310",
}

DEVICE_TOKENS = sorted(DEVICE_MAP.keys(), key=len, reverse=True)

TRUNCATED_DEVICE_MAP = {
    "6": "Pixel 6",
    "13": "iPhone 13",
    "11": "Xiaomi Mi 11",
    "S10": "Samsung Galaxy S10",
    "P30": "Huawei P30",
    "3310": "Nokia 3310",
}

def is_null(val):
    return val is None or (isinstance(val, float) and np.isnan(val))

def extract_device_from_location(location_val):
    """Split a corrupted location like 'London Pixel' → ('London', 'Pixel 6')."""
    if is_null(location_val):
        return np.nan, np.nan
    loc = str(location_val).strip()
    for token in DEVICE_TOKENS:
        if token in loc:
            clean_loc = loc.replace(token, "").strip()
            if clean_loc.lower() == "none" or clean_loc == "":
                clean_loc = np.nan
            return clean_loc, DEVICE_MAP[token]
    return loc, np.nan

def fix_truncated_device(device_val):
    """Map truncated device strings like '6' → 'Pixel 6'."""
    if is_null(device_val):
        return np.nan
    d = str(device_val).strip()
    return TRUNCATED_DEVICE_MAP.get(d, d)

# Apply fixes using NumPy vectorization
location_clean = np.empty(n_rows, dtype=object)
device_from_loc = np.empty(n_rows, dtype=object)

for i in range(n_rows):
    loc, dev = extract_device_from_location(data['location'][i])
    location_clean[i] = loc
    device_from_loc[i] = dev

device_clean = np.array([fix_truncated_device(d) for d in data['device']])

# Merge device columns: I prefer full name if valid
device_final = np.empty(n_rows, dtype=object)
for i in range(n_rows):
    if not is_null(device_clean[i]) and device_clean[i] in DEVICE_MAP.values():
        device_final[i] = device_clean[i]
    else:
        device_final[i] = device_from_loc[i]

data['location'] = list(location_clean)
data['device'] = list(device_final)


# Encode txn_type
unique_txn_types = sorted(set(t for t in data['txn_type'] if t))
txn_type_enc = np.array([unique_txn_types.index(t) if t in unique_txn_types else -1 for t in data['txn_type']])
data['txn_type_enc'] = list(txn_type_enc)
print(f"\nRe-encoded  txn_type_enc : {len(unique_txn_types)} values")


# Build helper structures
user_devices = defaultdict(list)
user_locations = defaultdict(list)
user_amounts = defaultdict(list)
user_counts = defaultdict(int)

for i in range(n_rows):
    user = data['user'][i]
    user_counts[user] += 1
    if not is_null(data['device'][i]):
        user_devices[user].append(data['device'][i])
    if not is_null(data['location'][i]):
        user_locations[user].append(data['location'][i])
    amt = data['amt'][i]
    if not is_null(amt):
        user_amounts[user].append(float(amt))

# Helper: get mode
def get_mode(lst):
    if not lst:
        return None
    counts = defaultdict(int)
    for item in lst:
        counts[item] += 1
    return max(counts, key=counts.get)

# This calculates preferred device & device_mismatch
preferred_device = np.empty(n_rows, dtype=object)
device_mismatch = np.zeros(n_rows, dtype=int)

for i in range(n_rows):
    user = data['user'][i]
    pref = get_mode(user_devices.get(user, []))
    preferred_device[i] = pref if pref else "Unknown"
    if is_null(data['device'][i]):
        device_mismatch[i] = 1
    else:
        device_mismatch[i] = 0 if data['device'][i] == pref else 1

#This calculate preferred location & location_mismatch
preferred_location = np.empty(n_rows, dtype=object)
location_mismatch = np.zeros(n_rows, dtype=int)

for i in range(n_rows):
    user = data['user'][i]
    pref = get_mode(user_locations.get(user, []))
    preferred_location[i] = pref if pref else "Unknown"
    if is_null(data['location'][i]):
        location_mismatch[i] = 1
    else:
        location_mismatch[i] = 0 if data['location'][i] == pref else 1

# Calculates user_mean_amt & amt_zscore
user_mean_amt = np.empty(n_rows, dtype=float)
user_std_amt = np.empty(n_rows, dtype=float)
amt_zscore = np.empty(n_rows, dtype=float)

for i in range(n_rows):
    user = data['user'][i]
    amounts = user_amounts.get(user, [0])
    
    if amounts:
        mean = np.mean(amounts)
        std = np.std(amounts)
    else:
        mean = 0
        std = 1
    
    user_mean_amt[i] = mean
    user_std_amt[i] = std
    
    amt = data['amt'][i]
    if is_null(amt) or std == 0:
        amt_zscore[i] = 0
    else:
        amt_zscore[i] = (float(amt) - mean) / std

data['preferred_device'] = list(preferred_device)
data['device_mismatch'] = list(device_mismatch)
data['preferred_location'] = list(preferred_location)
data['location_mismatch'] = list(location_mismatch)
data['user_mean_amt'] = list(user_mean_amt)
data['amt_zscore'] = list(amt_zscore)

print("Recalculated derived features on the clean data")


def parse_datetime(ts_str):
    """Parse various datetime formats"""
    if not ts_str or (isinstance(ts_str, float) and np.isnan(ts_str)):
        return None
    try:
        # Try ISO format first
        return datetime.fromisoformat(str(ts_str).replace('Z', '+00:00'))
    except:
        try:
            # Try common formats
            for fmt in ['%Y-%m-%d %H:%M:%S', '%Y-%m-%d', '%m/%d/%Y %H:%M:%S']:
                try:
                    return datetime.strptime(str(ts_str), fmt)
                except:
                    pass
        except:
            pass
    return None

# This parses timestamps
timestamps = np.array([parse_datetime(ts) for ts in data['timestamp']], dtype=object)
data['timestamp_obj'] = list(timestamps)

# Extract temporal features
hour_of_day = np.array([ts.hour if ts else 0 for ts in timestamps], dtype=int)
day_of_week = np.array([ts.weekday() if ts else 0 for ts in timestamps], dtype=int)
data['hour_of_day'] = list(hour_of_day)
data['day_of_week'] = list(day_of_week)

# Sort by user and timestamp for time_since_last_txn calculation
indices = list(range(n_rows))
indices.sort(key=lambda i: (data['user'][i], timestamps[i] if timestamps[i] else datetime.min))

# Calculates time_since_last_txn
time_since_last_txn = np.zeros(n_rows, dtype=float)
last_timestamp = {}

for idx in indices:
    user = data['user'][idx]
    current_ts = timestamps[idx]
    
    if user in last_timestamp and last_timestamp[user] and current_ts:
        delta = (current_ts - last_timestamp[user]).total_seconds()
        time_since_last_txn[idx] = max(0, delta)
    
    if current_ts:
        last_timestamp[user] = current_ts

data['time_since_last_txn'] = list(time_since_last_txn)

print("Recalculated temporal features")

# Fill nulls with "Unknown"
for i in range(n_rows):
    if is_null(data['location'][i]):
        data['location'][i] = "Unknown"
    if is_null(data['device'][i]):
        data['device'][i] = "Unknown"

# This encode device and location
unique_devices = sorted(set(data['device']))
unique_locations = sorted(set(data['location']))

device_enc = np.array([unique_devices.index(d) for d in data['device']])
location_enc = np.array([unique_locations.index(l) for l in data['location']])

data['device_enc'] = list(device_enc)
data['location_enc'] = list(location_enc)

# Count remaining nulls
null_count = sum(1 for row in data.values() for val in (row if not isinstance(row, list) else row) if is_null(val))
print(f"\nAfter impute  — total nulls: {null_count}")
print(f"Re-encoded  device_enc   : {len(unique_devices)} values")
print(f"Re-encoded  location_enc : {len(unique_locations)} values")


id_cols = ["timestamp", "user"]
raw_cols = ["txn_type", "amt", "location", "device"]
feature_cols = [
    "txn_type_enc", "amt", "amt_zscore",
    "hour_of_day", "day_of_week",
    "user_mean_amt", "user_txn_count",
    "device_enc", "device_mismatch",
    "location_enc", "location_mismatch",
    "time_since_last_txn", "anomaly_score",
]
meta_cols = ["preferred_device", "preferred_location"]
label_cols = ["anomaly"]

final_cols = id_cols + raw_cols + feature_cols + meta_cols + label_cols
final_cols = [c for c in final_cols if c in data]

# Writes eventually CSV output
with open(OUTPUT_PATH, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=final_cols)
    writer.writeheader()
    
    for i in range(n_rows):
        row = {}
        for col in final_cols:
            val = data[col][i]
            # Convert numpy types and None to string
            if val is None or (isinstance(val, float) and np.isnan(val)):
                row[col] = ""
            elif isinstance(val, (np.integer, np.floating)):
                row[col] = str(val)
            else:
                row[col] = str(val)
        writer.writerow(row)

print(f"\nExported to {OUTPUT_PATH}")

