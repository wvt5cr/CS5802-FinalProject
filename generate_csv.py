import csv
import random

n_points = 1000000
slope = 3.5
intercept = 2.0
noise_std = 1.0

# Open CSV file for writing
with open("data.csv", mode="w", newline="") as file:
  writer = csv.writer(file)
  writer.writerow(["x", "y"])

  for _ in range(n_points):
    x = random.uniform(0, 10)
    y = slope * x + intercept + random.gauss(0, noise_std)
    writer.writerow([x, y])

print("Generated data.csv.")
