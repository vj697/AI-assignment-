# Offline Hinglish Command Parser (On-Device AI Model)

## Overview
This project implements a lightweight Hinglish command parser designed for delivery partners operating in low-connectivity environments.
The model runs fully offline on CPU devices and converts Hinglish text commands into structured intents and slots.

Example:

Input:
bhai next order ka address batao

Output:
{
  "intent": "get_address",
  "slots": {"order": "next"}
}

---

## Problem Statement
Delivery partners frequently lose connectivity in elevators, basements, and low-network regions. 
This system enables offline understanding of partner commands using a compact neural network (<50MB) suitable for mobile deployment.

---

## Data Strategy
Since no labeled dataset was provided, a synthetic Hinglish dataset was generated using structured prompts.

Dataset characteristics:
- Training samples: ~300
- Validation samples: ~60
- Balanced across 8 delivery partner intents:
  - get_address
  - call_customer
  - mark_delivered
  - mark_picked_up
  - report_delay
  - navigation_help
  - order_issue
  - customer_unavailable
- Hinglish phrasing with informal tone, spelling variations, and real delivery context

---

## Model Architecture
A compact character-level BiGRU architecture was implemented.

Architecture:
- Character embedding layer
- 2-layer bidirectional GRU encoder
- Shared representation layer
- Dual prediction heads:
  - Intent classification
  - Slot classification

### Why Character-Level Tokenization?
- Handles Hinglish naturally
- Robust to spelling mistakes
- Small vocabulary leading to smaller model size
- Suitable for short command inputs

---

## Training Configuration
- Framework: PyTorch
- Optimizer: Adam
- Learning Rate: 1e-3
- Batch Size: 32
- Epochs: 20
- Loss: Joint intent and slot classification loss

---

## Results
Validation performance:
- Intent Accuracy: ~0.85–0.90
- Slot Accuracy: ~0.95+

Model size:
- PyTorch model: ~1.8 MB
- ONNX model: ~1.9 MB

The model satisfies the requirement of being under 50MB for deployment.

---

## Running Training
From the `src` directory:

```bash
python train.py

python infer.py

example:
Enter Hinglish command: customer ko call laga do
{'intent': 'call_customer', 'slots': {}}


