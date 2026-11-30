
import sqlite3

connection = sqlite3.connect("data/tataplay.db")

query = "SELECT name FROM sqlite_master WHERE type='table'"

tables = connection.execute(query).fetchall()

print("Tables in tataplay.db:")

for table in tables:
    print(table[0])

connection.close()

