value_a = [14.58, 48.52, 97.22, 113.99, 174.73, 212.72, 277.38]
value_b = [14.76, 49.1, 99.99, 117.53, 181.22, 220.14, 294.8]
new_values = []

for i in range(len(value_a)):
    new_values.append(value_a[i] - value_b[i] )

print(new_values)
print(len(value_a))