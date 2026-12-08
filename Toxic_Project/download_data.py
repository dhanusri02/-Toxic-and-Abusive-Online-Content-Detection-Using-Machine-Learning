import pandas as pd
import random

toxic = ["You are stupid", "Shut up idiot", "I hate you", "You are worst", "You are disgusting", "Go die fool", "You are liar", "You are annoying"]
safe = ["You are wonderful", "I love this", "Great work", "Nice video", "Thank you so much", "Excellent work", "You are kind", "I enjoyed this"]

comments = []
labels = []

for i in range(2500):
    comments.append(random.choice(toxic))
    labels.append(1)

for i in range(2500):
    comments.append(random.choice(safe))
    labels.append(0)

df = pd.DataFrame({'comment_text': comments, 'toxic': labels})
df.to_csv("train.csv", index=False)
print("train.csv ready!")