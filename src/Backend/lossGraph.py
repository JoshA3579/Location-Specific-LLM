import json
import os
import matplotlib.pyplot as plt

# Load your file
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, '../../results/Diets/results (3)/outputs/checkpoint-500/trainer_state.json')
with open(file_path, 'r') as f:
    data = json.load(f)

# Extract loss and steps
steps = [entry['step'] for entry in data['log_history'] if 'loss' in entry]
loss = [entry['loss'] for entry in data['log_history'] if 'loss' in entry]

valStep = [entry['step'] for entry in data['log_history'] if 'eval_loss' in entry]
valLoss = [entry['eval_loss'] for entry in data['log_history'] if 'eval_loss' in entry]

# Create the plot
plt.figure(figsize=(10, 5))
plt.plot(steps, loss, label='Training Loss', color='blue')
if valStep:
    plt.plot(valStep, valLoss, label='Validation Loss', color='#ff2d55', linestyle='--', marker='o', markersize=4)
plt.xlabel('Steps')
plt.ylabel('Loss')
plt.title('Llama 3.2 Fine-Tuning Loss Curve')
plt.legend()
plt.grid(True)
plt.savefig('loss_curve.png') # Save this for your LaTeX report!
plt.show()