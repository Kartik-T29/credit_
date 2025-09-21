import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(202)

# Generate 10 test entries
n = 10
beneficiary_id = np.arange(2001, 2011)  # new IDs
loan_amount = np.random.randint(5000, 50000, size=n)
total_payments = np.full(n, 12)
on_time_payments = np.random.randint(6, 12, size=n)
avg_recharge = np.random.randint(50, 300, size=n)
electricity_kwh = np.random.randint(50, 400, size=n)

# Create DataFrame
df_test = pd.DataFrame({
    "beneficiary_id": beneficiary_id,
    "loan_amount": loan_amount,
    "total_payments": total_payments,
    "on_time_payments": on_time_payments,
    "avg_recharge": avg_recharge,
    "electricity_kwh": electricity_kwh
})

# Save to CSV
test_csv_file = "data/beneficiary_test_data.csv"
df_test.to_csv(test_csv_file, index=False)

test_csv_file
