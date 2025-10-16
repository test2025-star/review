import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ===================== CONFIG =====================
class Config:
    MODEL_NAME = "vinai/phobert-large"
    MAX_LENGTH = 256
    BATCH_SIZE = 8
    EPOCHS_STAGE1 = 5
    EPOCHS_STAGE2 = 5
    LR_STAGE1 = 2e-5
    LR_STAGE2 = 2e-5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    CATEGORIES = ['giai_tri', 'luu_tru', 'nha_hang', 'an_uong', 'van_chuyen', 'mua_sam']
    NUM_LABELS = len(CATEGORIES)
    
    # Paths
    TRAIN_PATH = 'train.csv'
    TEST_PATH = 'test.csv'
    OUTPUT_PATH = 'submission.csv'
    
    # Model save paths
    STAGE1_MODEL_PATH = 'stage1_model.pt'
    STAGE2_MODEL_PATH = 'stage2_model.pt'

config = Config()

# ===================== DATASET =====================
class ReviewDataset(Dataset):
    """Dataset cho Stage 1: Multi-label Classification"""
    def __init__(self, dataframe, tokenizer, max_length, is_test=False):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_test = is_test
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        text = str(self.data.iloc[idx]['Review'] if not self.is_test else self.data.iloc[idx]['review'])
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }
        
        if not self.is_test:
            labels = torch.tensor([
                self.data.iloc[idx][cat] for cat in config.CATEGORIES
            ], dtype=torch.float)
            item['labels'] = labels
            
        return item

class SentimentDataset(Dataset):
    """Dataset cho Stage 2: Sentiment Analysis (chỉ các danh mục có label > 0)"""
    def __init__(self, dataframe, tokenizer, max_length, category):
        # Lọc chỉ lấy samples có danh mục này > 0
        self.data = dataframe[dataframe[category] > 0].reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.category = category
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        text = str(self.data.iloc[idx]['Review'])
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        sentiment = torch.tensor(self.data.iloc[idx][self.category], dtype=torch.float)
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'sentiment': sentiment
        }

# ===================== MODELS =====================
class Stage1Model(nn.Module):
    """Stage 1: Multi-label Binary Classification"""
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits

class Stage2Model(nn.Module):
    """Stage 2: Sentiment Regression (1-5 stars)"""
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.regressor = nn.Linear(self.bert.config.hidden_size, 1)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        score = self.regressor(pooled_output)
        return score.squeeze(-1)  # Output: batch_size

# ===================== TRAINING STAGE 1 =====================
def train_stage1(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0
    criterion = nn.BCEWithLogitsLoss()
    
    for batch in tqdm(train_loader, desc="Training Stage 1"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        
        # Binary labels: 0 nếu sentiment = 0, 1 nếu sentiment > 0
        binary_labels = (labels > 0).float()
        loss = criterion(logits, binary_labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)

def evaluate_stage1(model, val_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating Stage 1"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(input_ids, attention_mask)
            preds = torch.sigmoid(logits) > 0.5
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append((labels > 0).cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    # Micro F1-score
    f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    return f1_micro

# ===================== TRAINING STAGE 2 =====================
def train_stage2(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0
    criterion = nn.MSELoss()
    
    for batch in tqdm(train_loader, desc="Training Stage 2"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        sentiments = batch['sentiment'].to(device)
        
        optimizer.zero_grad()
        predictions = model(input_ids, attention_mask)
        loss = criterion(predictions, sentiments)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)

def evaluate_stage2(model, val_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating Stage 2"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            sentiments = batch['sentiment'].to(device)
            
            predictions = model(input_ids, attention_mask)
            
            # Clip predictions to [1, 5] range
            predictions = torch.clamp(predictions, 1, 5)
            
            all_preds.append(predictions.cpu().numpy())
            all_labels.append(sentiments.cpu().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    # Round predictions to nearest integer
    all_preds_rounded = np.round(all_preds)
    
    # Accuracy
    accuracy = np.mean(all_preds_rounded == all_labels)
    return accuracy

# ===================== MAIN TRAINING PIPELINE =====================
def main_training():
    print("🚀 Starting PhoBERT 2-Stage Training Pipeline")
    print(f"Device: {config.DEVICE}")
    print(f"Categories: {config.CATEGORIES}\n")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    # Load data
    print("📊 Loading training data...")
    train_df = pd.read_csv(config.TRAIN_PATH)
    print(f"Total training samples: {len(train_df)}\n")
    
    # ==================== STAGE 1: Multi-label Classification ====================
    print("=" * 60)
    print("STAGE 1: Multi-label Classification (Category Detection)")
    print("=" * 60)
    
    train_dataset = ReviewDataset(train_df, tokenizer, config.MAX_LENGTH)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    
    stage1_model = Stage1Model(config.MODEL_NAME, config.NUM_LABELS).to(config.DEVICE)
    optimizer1 = torch.optim.AdamW(stage1_model.parameters(), lr=config.LR_STAGE1)
    
    print("Training Stage 1 model...")
    best_f1 = 0
    for epoch in range(config.EPOCHS_STAGE1):
        train_loss = train_stage1(stage1_model, train_loader, optimizer1, config.DEVICE)
        f1_micro = evaluate_stage1(stage1_model, train_loader, config.DEVICE)
        
        print(f"Epoch {epoch+1}/{config.EPOCHS_STAGE1}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Micro F1-Score: {f1_micro:.4f}")
        
        if f1_micro > best_f1:
            best_f1 = f1_micro
            torch.save(stage1_model.state_dict(), config.STAGE1_MODEL_PATH)
            print(f"  ✅ Saved best Stage 1 model (F1={best_f1:.4f})")
        print()
    
    print(f"✅ Stage 1 completed! Best F1-Score: {best_f1:.4f}\n")
    
    # ==================== STAGE 2: Sentiment Analysis ====================
    print("=" * 60)
    print("STAGE 2: Sentiment Analysis (Rating Prediction)")
    print("=" * 60)
    
    # Train một model riêng cho từng category
    stage2_models = {}
    
    for category in config.CATEGORIES:
        print(f"\n📍 Training sentiment model for: {category}")
        
        # Tạo dataset chỉ chứa samples có category này
        cat_dataset = SentimentDataset(train_df, tokenizer, config.MAX_LENGTH, category)
        
        if len(cat_dataset) == 0:
            print(f"  ⚠️  No samples for {category}, skipping...")
            continue
        
        print(f"  Samples with {category}: {len(cat_dataset)}")
        
        cat_loader = DataLoader(cat_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
        
        stage2_model = Stage2Model(config.MODEL_NAME).to(config.DEVICE)
        optimizer2 = torch.optim.AdamW(stage2_model.parameters(), lr=config.LR_STAGE2)
        
        best_acc = 0
        for epoch in range(config.EPOCHS_STAGE2):
            train_loss = train_stage2(stage2_model, cat_loader, optimizer2, config.DEVICE)
            accuracy = evaluate_stage2(stage2_model, cat_loader, config.DEVICE)
            
            print(f"  Epoch {epoch+1}/{config.EPOCHS_STAGE2} - Loss: {train_loss:.4f}, Acc: {accuracy:.4f}")
            
            if accuracy > best_acc:
                best_acc = accuracy
                stage2_models[category] = stage2_model.state_dict()
        
        print(f"  ✅ Best accuracy for {category}: {best_acc:.4f}")
    
    # Save all Stage 2 models
    torch.save(stage2_models, config.STAGE2_MODEL_PATH)
    print(f"\n✅ Stage 2 completed! Models saved.\n")

# ===================== INFERENCE =====================
def inference():
    print("🔮 Starting Inference...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    # Load test data
    test_df = pd.read_csv(config.TEST_PATH)
    print(f"Test samples: {len(test_df)}")
    
    # Load Stage 1 model
    stage1_model = Stage1Model(config.MODEL_NAME, config.NUM_LABELS).to(config.DEVICE)
    stage1_model.load_state_dict(torch.load(config.STAGE1_MODEL_PATH, map_location=config.DEVICE))
    stage1_model.eval()
    
    # Load Stage 2 models
    stage2_models_dict = torch.load(config.STAGE2_MODEL_PATH, map_location=config.DEVICE)
    stage2_models = {}
    for cat, state_dict in stage2_models_dict.items():
        model = Stage2Model(config.MODEL_NAME).to(config.DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
        stage2_models[cat] = model
    
    # Create test dataset
    test_dataset = ReviewDataset(test_df, tokenizer, config.MAX_LENGTH, is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Predictions
    results = []
    
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader, desc="Predicting")):
            input_ids = batch['input_ids'].to(config.DEVICE)
            attention_mask = batch['attention_mask'].to(config.DEVICE)
            
            # Stage 1: Detect categories
            logits = stage1_model(input_ids, attention_mask)
            category_probs = torch.sigmoid(logits)
            detected_categories = (category_probs > 0.5).cpu().numpy()
            
            # Stage 2: Predict sentiment for detected categories
            batch_size = input_ids.size(0)
            for i in range(batch_size):
                row_result = [0] * config.NUM_LABELS
                
                for j, cat in enumerate(config.CATEGORIES):
                    if detected_categories[i, j]:
                        if cat in stage2_models:
                            # Predict sentiment
                            sentiment_model = stage2_models[cat]
                            pred = sentiment_model(
                                input_ids[i:i+1],
                                attention_mask[i:i+1]
                            )
                            score = torch.clamp(pred, 1, 5).item()
                            row_result[j] = int(round(score))
                        else:
                            # Fallback: nếu không có model cho category này
                            row_result[j] = 3  # Neutral score
                
                results.append(row_result)
    
    # Create submission
    submission = pd.DataFrame({
        'stt': range(1, len(results) + 1),
        **{cat: [r[i] for r in results] for i, cat in enumerate(config.CATEGORIES)}
    })
    
    submission.to_csv(config.OUTPUT_PATH, index=False)
    print(f"\n✅ Predictions saved to {config.OUTPUT_PATH}")
    print(f"\nSample predictions:")
    print(submission.head(10))

# ===================== MAIN =====================
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python script.py train    # Train models")
        print("  python script.py infer    # Run inference")
        sys.exit(1)
    
    mode = sys.argv[1]
    
    if mode == "train":
        main_training()
    elif mode == "infer":
        inference()
    else:
        print(f"Unknown mode: {mode}")