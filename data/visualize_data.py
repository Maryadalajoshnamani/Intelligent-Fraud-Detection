
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("data/creditcard.csv")

# Fraud and legitimate transaction counts
sns.countplot(data=data, x="Class")

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Legitimate", "Fraud"])

plt.tight_layout()
plt.savefig("reports/transaction_distribution.png")
plt.show()

# Transaction amount distribution
plt.figure(figsize=(9, 5))

sns.histplot(
    data=data,
    x="Amount",
    hue="Class",
    bins=50,
    element="step",
    stat="count"
)

plt.title("Transaction Amount Distribution")
plt.tight_layout()
plt.savefig("reports/amount_distribution.png")
plt.show()
