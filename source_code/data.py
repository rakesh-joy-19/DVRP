
# data.py
import pandas as pd
import numpy as np

def read_solomon_instance(filepath, start_customer=1, num_customers=None):
    start_processing = False
    customer_data = []
    current_count = 0

    with open(filepath, 'r') as file_handle:
        for line in file_handle:
            if start_processing:
                if line.strip():
                    parts = line.split()
                    if parts[0].isdigit():
                        current_count += 1
                        if current_count >= start_customer:
                            demand = round(float(parts[3]))
                            if demand == 0:
                                demand = np.random.randint(1, 6)

                            customer_data.append({
                                'customer_id': int(parts[0]),
                                'x_coord': float(parts[1]),
                                'y_coord': float(parts[2]),
                                'demand': demand,
                            })

                            if num_customers is not None and len(customer_data) >= num_customers:
                                break
            elif 'CUST NO.' in line:
                start_processing = True

    return customer_data

def get_customers_from_file(filepath, start_customer, num_customers=None):
    return read_solomon_instance(filepath, start_customer, num_customers)

def csv_generation(customers, csv_path):
    df_customers = pd.DataFrame(customers)
    df_customers['customer_id'] = range(1, len(df_customers) + 1)
    df_customers.to_csv(csv_path, index=False)
    return f"Data saved to CSV file at: {csv_path}"