import matplotlib.pyplot as plt
import seaborn as sns

# List of all classes
classes = [
    'abdominal wall', 'liver', 'gastrointestinal tract', 'fat',
    'grasper', 'connective tissue', 'blood', 'cystic duct', 'l-hook electrocautery',
    'gallbladder', 'hepatic vein', 'liver ligament'
]

# Dictionary of videos and their respective classes
videos_dict = {
    'video01': ['abdominal wall', 'black background', 'blood', 'connective tissue', 'cystic duct', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'l-hook electrocautery', 'liver'],
    'video09': ['abdominal wall', 'black background', 'fat', 'gastrointestinal tract', 'liver', 'liver ligament'],
    'video12': ['abdominal wall', 'black background', 'connective tissue', 'cystic duct', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'hepatic vein', 'l-hook electrocautery', 'liver'],
    'video17': ['abdominal wall', 'black background', 'cystic duct', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'l-hook electrocautery', 'liver'],
    'video18': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'l-hook electrocautery', 'liver'],
    'video20': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'l-hook electrocautery', 'liver'],
    'video24': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'liver'],
    'video25': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'liver'],
    'video26': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'liver'],
    'video27': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'liver'],
    'video28': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'liver'],
    'video35': ['black background', 'fat', 'gallbladder', 'grasper', 'liver'],
    'video37': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'grasper', 'l-hook electrocautery', 'liver'],
    'video43': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'grasper', 'liver'],
    'video48': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'l-hook electrocautery', 'liver'],
    'video52': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'grasper', 'l-hook electrocautery', 'liver'],
    'video55': ['abdominal wall', 'black background', 'fat', 'gallbladder', 'gastrointestinal tract', 'grasper', 'l-hook electrocautery', 'liver']
}

# Get a sorted list of videos
videos = sorted(videos_dict.keys())

# Create a binary matrix indicating presence/absence of each class in each video
data_matrix = []
for vid in videos:
    row = []
    video_classes = videos_dict[vid]
    for c in classes:
        if c in video_classes:
            row.append(1)
        else:
            row.append(0)
    data_matrix.append(row)

# Plot the heatmap
plt.figure(figsize=(12, len(videos)*0.5))
ax = sns.heatmap(data_matrix, annot=False, cmap='Blues', cbar=True, yticklabels=videos, xticklabels=classes, linewidths=0.5, linecolor='lightgray')

plt.title('Class Presence in Each Video')
plt.xlabel('Classes')
plt.ylabel('Videos')

# Rotate class labels on x-axis for better readability
plt.xticks(rotation=45, ha='right')

plt.tight_layout()

# Save the figure
plt.savefig('class_presence_heatmap.png', dpi=300)

# Show the figure
plt.show()
