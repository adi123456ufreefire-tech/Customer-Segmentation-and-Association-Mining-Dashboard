
import pandas as pd
import numpy as np

np.random.seed(42)

products = [
    "Milk", "Bread", "Eggs", "Butter", "Cheese",
    "Rice", "Flour", "Sugar", "Tea", "Coffee",
    "Chips", "Biscuits", "Juice", "Soap", "Shampoo",
    "Toothpaste", "Detergent", "Oil", "Pasta", "Chocolate"
]

customers = []
transactions = []

for customer_id in range(1, 601):

    customer_type = np.random.choice(
        ["Regular", "Premium", "Budget"],
        p=[0.45, 0.25, 0.30]
    )

    if customer_type == "Premium":
        orders = np.random.randint(12, 26)
        spending = 1800

    elif customer_type == "Regular":
        orders = np.random.randint(6, 16)
        spending = 900

    else:
        orders = np.random.randint(2, 10)
        spending = 400

    total_spent = 0

    for order in range(orders):

        transaction_id = f"T{customer_id}_{order + 1}"

        basket_size = np.random.randint(2, 7)

        basket = np.random.choice(
            products,
            size=basket_size,
            replace=False
        )

        order_amount = np.random.randint(
            100, spending + 301
        )

        total_spent += order_amount

        for product in basket:
            transactions.append({
                "CustomerID": customer_id,
                "TransactionID": transaction_id,
                "Product": product,
                "OrderAmount": order_amount
            })

    customers.append({
        "CustomerID": customer_id,
        "TotalOrders": orders,
        "TotalSpent": total_spent,
        "AverageOrderValue": round(
            total_spent / orders, 2
        ),
        "CustomerType": customer_type
    })


customer_df = pd.DataFrame(customers)
transaction_df = pd.DataFrame(transactions)

customer_df.to_csv("customers.csv", index=False)

transaction_df.to_csv(
    "transactions.csv", index=False
)

print("\nDataset generated successfully!")
print("Total Customers:", len(customer_df))
print(
    "Total Transactions:",
    transaction_df["TransactionID"].nunique()
)
print(
    "Total Product Records:",
    len(transaction_df)
)
