# Amazon Reviews Sentiment Analysis Notebook  

This Jupyter notebook demonstrates how to fine‑tune a **DistilBERT** model on a subset of the Amazon Reviews dataset to perform binary sentiment classification (positive vs. negative). It walks you through data loading, preprocessing, model training, and inference.

---

## 1. Setup  

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"CUDA available: {torch.cuda.is_available()}")
```

- Detects whether a GPU is available and prints the status.  
- All subsequent tensors and the model are moved to this device.

---

## 2. Load Data  

```python
raw_datasets = load_dataset("Cleanlab/amazon-reviews", "default")
train_subset = raw_datasets["train"].shuffle(seed=42).select(range(1000))
test_subset  = raw_datasets["test"].shuffle(seed=42).select(range(1000))
```

- Uses the HuggingFace `datasets` library to download the Amazon Reviews dataset.  
- Shuffles the data and selects the first 1,000 samples for training and testing each (great for quick experiments).  
- Replace `range(1000)` with the full dataset if you wish to train on more data.

---

## 3. Tokenization & PyTorch Dataset  

```python
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
```

- Loads the DistilBERT tokenizer.  
- `AmazonDataset` wraps each example into the format required by the transformer:  
  - `input_ids` (token IDs)  
  - `attention_mask`  
  - `labels` (0 for “negative”, 1 for “positive”)

```python
class AmazonDataset(Dataset):
    ...
```

The dataset automatically maps string labels (`"negative"`/`"positive"`) to binary labels and returns tensors ready for training.

---

## 4. DataLoaders  

```python
train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_dataloader  = DataLoader(test_dataset,  batch_size=16, shuffle=False)
```

- Batches of size 16 are created.  
- Shuffling is enabled for the training set to improve stochastic gradient descent.

---

## 5. Model & Optimizer  

```python
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, problem_type="single_label_classification"
)
model.to(device)
optimizer = AdamW(model.parameters(), lr=2e-5)
```

- Loads the pre‑trained DistilBERT model with a classification head for 2 classes.  
- Moves it to the selected device.  
- Uses the AdamW optimizer with a learning rate of `2e-5` (typical for fine‑tuning).

---

## 6. Training Loop  

```python
N_EPOCHS = 3
for epoch in range(N_EPOCHS):
    model.train()
    total_loss = 0
    for batch_idx, batch in enumerate(train_dataloader):
        ...
```

- Trains for 3 epochs.  
- For each batch:  
  - Transfers tensors to the device.  
  - Zeroes gradients, performs a forward pass, computes loss, back‑propagates, and updates weights.  
- Prints loss every 10 batches and the average epoch loss.

---

## 7. Inference Helper  

```python
def predict_amazon_rating(text):
    model.eval()
    encoding = tokenizer(..., return_tensors="pt")
    ...
    predicted_class_id = torch.argmax(logits, dim=1).item()
    return "positive" if predicted_class_id == 1 else "negative"
```

- Takes raw review text, tokenises it, runs it through the fine‑tuned model, and returns `"positive"` or `"negative"`.

---

## 8. Demo  

```python
example_review = "This product exceeded my expectations! Highly recommend it."
predicted_rating = predict_amazon_rating(example_review)
print(predicted_rating)  # e.g., "positive"
```

---

## How to Run

1. **Install dependencies**

   ```bash
   pip install torch transformers datasets
   ```

2. **Open Jupyter**

   ```bash
   jupyter notebook
   ```

3. **Execute cells sequentially** – the notebook will automatically print training progress and a sample inference result.

---

## Notes & Extensions

- **Dataset size**: The notebook uses a tiny subset for speed; replace the subset selection with the full dataset to achieve higher accuracy.  
- **Model choice**: DistilBERT is lightweight. For more performance you might try `bert-base-uncased` or `roberta-base`.  
- **Evaluation**: The notebook currently only trains. You can add evaluation code (e.g., accuracy, F1) after training to monitor performance on the test set.  
- **Persisting the model**: After training, use `model.save_pretrained("./finetuned_distilbert")` to store the checkpoint for later use.

---

Happy fine‑tuning!
