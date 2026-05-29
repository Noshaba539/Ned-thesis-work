
import json
import matplotlib.pyplot as plt

with open('metrics.json', 'r') as f:
    metrics = json.load(f)

before_unlearning = metrics.get('aggregated_accuracy_before', 0) * 100
after_unlearning = metrics.get('aggregated_accuracy_after', 0) * 100
ue = metrics.get('UE', 0)
rt = metrics.get('RT', 0)
ul = metrics.get('UL', 0)

labels = ['Before Unlearning', 'After Unlearning']
values = [before_unlearning, after_unlearning]

plt.figure(figsize=(8, 5))
plt.bar(labels, values, color=['#4c72b0', '#dd8452'])
plt.ylabel('Accuracy (%)')
plt.title('Machine Unlearning Accuracy Comparison')
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig('accuracy_comparison.png')

plt.figure(figsize=(8, 5))
plt.bar(['UE', 'RT', 'UL'], [ue * 100, rt * 100, ul * 100], color=['#4c72b0', '#55a868', '#c44e52'])
plt.ylabel('Metric value (%)')
plt.title('Privacy Metrics After Unlearning')
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig('privacy_metrics.png')

print('Visualization Saved Successfully')
