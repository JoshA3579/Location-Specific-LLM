import json
import os
import matplotlib.pyplot as plt

# Load your file
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, '../../results/checkpoint-2000/trainer_state.json')
with open(file_path, 'r') as f:
    data = json.load(f)

# Extract loss and steps
steps = [entry['step'] for entry in data['log_history'] if 'loss' in entry]
loss = [entry['loss'] for entry in data['log_history'] if 'loss' in entry]

# Create the plot
plt.figure(figsize=(10, 5))
plt.plot(steps, loss, label='Training Loss', color='blue')
plt.xlabel('Steps')
plt.ylabel('Loss')
plt.title('Llama 3.2 Fine-Tuning Loss Curve')
plt.legend()
plt.grid(True)
plt.savefig('loss_curve.png') # Save this for your LaTeX report!
plt.show()