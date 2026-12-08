import pandas as pd

data = {
    'comment_text': [
        "You are a wonderful person, great job",
        "I love this, thank you so much",
        "This is amazing, keep it up",
        "You are so stupid and dumb",
        "Shut up you idiot, no one likes you",
        "I hate you, go away",
        "Great work, very helpful",
        "You are an amazing friend",
        "You are the worst, useless fellow",
        "Kill yourself you fool",
        "Nice video, loved it",
        "Thank you for helping me",
        "You are a disgusting person",
        "I really enjoyed this",
        "You are so annoying, stop talking",
        "Excellent explanation, thanks",
        "You are a liar and a cheat",
        "This is very good",
        "I hate your stupid face",
        "You are so kind"
    ],
    'toxic': [0,0,0,1,1,1,0,0,1,1,0,0,1,0,1,0,1,0,1,0]
}

df = pd.DataFrame(data)
df.to_csv("train.csv", index=False)
print("train.csv created!")