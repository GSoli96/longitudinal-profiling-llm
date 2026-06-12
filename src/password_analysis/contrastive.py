"""
LLM Password Generator with Adversarial Training from CV Data
Author: AI Assistant
Requirements: torch, transformers, datasets, scikit-learn, nltk, zxcvbn
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import json
import re
from typing import List, Dict, Tuple
import random
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ==============================
# 1. DATA COLLECTION & PROCESSING
# ==============================

class CVProcessor:
    """Process CV data and extract structured information"""
    
    def __init__(self):
        # Keywords for extraction
        self.skill_keywords = [
            'python', 'java', 'sql', 'javascript', 'c++', 'c#', 'html', 'css',
            'machine learning', 'deep learning', 'data analysis', 'aws',
            'docker', 'kubernetes', 'react', 'angular', 'node.js', 'mongodb',
            'postgresql', 'mysql', 'git', 'linux', 'agile', 'scrum'
        ]
        
        self.hobby_keywords = [
            'reading', 'writing', 'photography', 'gaming', 'hiking', 'cycling',
            'running', 'swimming', 'traveling', 'cooking', 'music', 'painting',
            'gardening', 'yoga', 'meditation', 'chess', 'soccer', 'basketball'
        ]
    
    def parse_cv_text(self, cv_text: str) -> Dict:
        """Extract structured information from CV text"""
        
        # Basic information extraction using regex
        info = {
            'full_name': self._extract_name(cv_text),
            'birth_year': self._extract_birth_year(cv_text),
            'education': self._extract_education(cv_text),
            'work_experience': self._extract_experience(cv_text),
            'skills': self._extract_skills(cv_text),
            'hobbies': self._extract_hobbies(cv_text),
            'raw_text': cv_text[:500]  # Truncated for embedding
        }
        
        return info
    
    def _extract_name(self, text: str) -> str:
        """Simple name extraction (for demo purposes)"""
        # In real scenario, use proper NER
        patterns = [
            r'Name:\s*([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'Full Name:\s*([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'([A-Z][a-z]+\s+[A-Z][a-z]+)\s+Curriculum'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return "John Doe"  # Default
    
    def _extract_birth_year(self, text: str) -> int:
        """Extract birth year"""
        patterns = [
            r'born\s+in\s+(\d{4})',
            r'birth.*?(\d{4})',
            r'year.*?(\d{4})',
            r'age.*?\d+.*?(\d{4})'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                year = int(match.group(1))
                if 1950 <= year <= 2005:  # Reasonable range
                    return year
        
        return random.randint(1980, 1995)  # Default
    
    def _extract_education(self, text: str) -> List[str]:
        """Extract education information"""
        education = []
        patterns = [
            r'(University|College|School|Institute)[^.]*?(\d{4})',
            r'Bachelor[^.]*?(\d{4})',
            r'Master[^.]*?(\d{4})',
            r'PhD[^.]*?(\d{4})'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            education.extend(matches)
        
        return education[:3]  # Return top 3
    
    def _extract_experience(self, text: str) -> List[str]:
        """Extract work experience"""
        experience = []
        company_patterns = [
            r'at\s+([A-Z][a-zA-Z\s&]+)',
            r'worked at\s+([A-Z][a-zA-Z\s&]+)',
            r'company:\s*([A-Z][a-zA-Z\s&]+)'
        ]
        
        for pattern in company_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            experience.extend(matches)
        
        return list(set(experience))[:5]  # Unique, max 5
    
    def _extract_skills(self, text: str) -> List[str]:
        """Extract skills using keyword matching"""
        text_lower = text.lower()
        found_skills = []
        
        for skill in self.skill_keywords:
            if skill in text_lower:
                found_skills.append(skill)
        
        return found_skills[:10]  # Max 10 skills
    
    def _extract_hobbies(self, text: str) -> List[str]:
        """Extract hobbies"""
        text_lower = text.lower()
        found_hobbies = []
        
        for hobby in self.hobby_keywords:
            if hobby in text_lower:
                found_hobbies.append(hobby)
        
        return found_hobbies[:5]  # Max 5 hobbies
    
    def generate_weak_passwords(self, cv_info: Dict) -> List[str]:
        """Generate weak passwords based on CV info (for training)"""
        weak_passwords = []
        
        # Pattern 1: Name + Year
        if cv_info['full_name'] and cv_info['birth_year']:
            name_parts = cv_info['full_name'].split()
            if len(name_parts) >= 2:
                weak_passwords.append(f"{name_parts[0].lower()}{cv_info['birth_year']}")
                weak_passwords.append(f"{name_parts[-1].lower()}{cv_info['birth_year']}")
        
        # Pattern 2: Skill + Number
        if cv_info['skills']:
            for skill in cv_info['skills'][:2]:
                weak_passwords.append(f"{skill}123")
                weak_passwords.append(f"{skill}{random.randint(1, 99)}")
        
        # Pattern 3: Hobby + Year
        if cv_info['hobbies']:
            for hobby in cv_info['hobbies'][:2]:
                weak_passwords.append(f"{hobby}{cv_info['birth_year'] % 100}")
        
        # Pattern 4: Simple combinations
        if cv_info['full_name'] and cv_info['skills']:
            name_parts = cv_info['full_name'].split()
            if name_parts and cv_info['skills']:
                weak_passwords.append(f"{name_parts[0].lower()}{cv_info['skills'][0]}")
        
        return weak_passwords
    
    def generate_strong_passwords(self, cv_info: Dict) -> List[str]:
        """Generate strong passwords (ground truth for training)"""
        strong_passwords = []
        
        # Leet substitutions dictionary
        leet_dict = {
            'a': '@', 'e': '3', 'i': '1', 'o': '0', 's': '$', 't': '7'
        }
        
        # Generate 5 strong passwords per CV
        for _ in range(5):
            # Strategy 1: Acronym with special chars
            if cv_info['skills'] and cv_info['hobbies']:
                skill_initials = ''.join([s[0].upper() for s in cv_info['skills'][:3]])
                hobby_initials = ''.join([h[0].lower() for h in cv_info['hobbies'][:2]])
                special_chars = random.choice(['!@#', '$%^', '&*()', '!!'])
                numbers = str(random.randint(10, 99))
                
                password = f"{skill_initials}{hobby_initials}{special_chars}{numbers}"
                strong_passwords.append(password)
            
            # Strategy 2: Leet transformation
            if cv_info['full_name']:
                name = cv_info['full_name'].split()[0].lower()
                leet_name = ''.join(leet_dict.get(c, c) for c in name)
                special = random.choice(['!', '@', '#', '$', '%'])
                year_part = str(cv_info['birth_year'])[-2:]
                
                password = f"{leet_name}{special}{year_part}"
                strong_passwords.append(password)
            
            # Strategy 3: Random strong password (not based on CV)
            length = random.randint(12, 16)
            chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*'
            random_password = ''.join(random.choice(chars) for _ in range(length))
            strong_passwords.append(random_password)
        
        return list(set(strong_passwords))  # Remove duplicates

# ==============================
# 2. DATASET CLASSES
# ==============================

class CVPasswordDataset(Dataset):
    """Dataset for CV-based password generation"""
    
    def __init__(self, cv_data: List[Dict], processor: CVProcessor, 
                 tokenizer, max_length: int = 512):
        self.cv_data = cv_data
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        self._prepare_dataset()
    
    def _prepare_dataset(self):
        """Prepare training examples from CV data"""
        print("Preparing dataset...")
        
        for cv_info in self.cv_data:
            # Generate weak passwords (negative examples)
            weak_passwords = self.processor.generate_weak_passwords(cv_info)
            for pwd in weak_passwords:
                self.examples.append({
                    'cv_text': cv_info['raw_text'],
                    'password': pwd,
                    'label': 0,  # Weak
                    'cv_info': cv_info
                })
            
            # Generate strong passwords (positive examples)
            strong_passwords = self.processor.generate_strong_passwords(cv_info)
            for pwd in strong_passwords:
                self.examples.append({
                    'cv_text': cv_info['raw_text'],
                    'password': pwd,
                    'label': 1,  # Strong
                    'cv_info': cv_info
                })
        
        print(f"Dataset prepared: {len(self.examples)} examples")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Tokenize CV text
        cv_tokens = self.tokenizer(
            example['cv_text'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Encode password (character-level)
        password_encoded = self._encode_password(example['password'])
        
        return {
            'input_ids': cv_tokens['input_ids'].squeeze(),
            'attention_mask': cv_tokens['attention_mask'].squeeze(),
            'password': example['password'],
            'password_encoded': password_encoded,
            'label': torch.tensor(example['label'], dtype=torch.float32),
            'cv_info': example['cv_info']
        }
    
    def _encode_password(self, password: str) -> torch.Tensor:
        """Encode password as tensor (character-level)"""
        # Simple character encoding (0-25: a-z, 26-51: A-Z, 52-61: 0-9, 62-67: special)
        char_to_idx = {}
        
        # Lowercase
        for i, char in enumerate('abcdefghijklmnopqrstuvwxyz'):
            char_to_idx[char] = i
        
        # Uppercase
        for i, char in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
            char_to_idx[char] = i + 26
        
        # Digits
        for i, char in enumerate('0123456789'):
            char_to_idx[char] = i + 52
        
        # Special characters
        special_chars = '!@#$%^&*()-_=+[]{}|;:,.<>?'
        for i, char in enumerate(special_chars):
            char_to_idx[char] = i + 62
        
        # Default for unknown chars
        default_idx = len(char_to_idx)
        
        # Encode
        encoded = []
        for char in password[:20]:  # Max 20 chars
            encoded.append(char_to_idx.get(char, default_idx))
        
        # Pad to 20
        while len(encoded) < 20:
            encoded.append(default_idx)
        
        return torch.tensor(encoded, dtype=torch.long)

# ==============================
# 3. MODEL ARCHITECTURES
# ==============================

class PasswordGenerator(nn.Module):
    """LLM-based password generator from CV text"""
    
    def __init__(self, vocab_size: int = 100, embedding_dim: int = 256, 
                 hidden_dim: int = 512, num_layers: int = 3):
        super().__init__()
        
        # CV Encoder (BERT-like)
        self.cv_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=8,
                dim_feedforward=hidden_dim,
                dropout=0.1
            ),
            num_layers=num_layers
        )
        
        # CV Embedding
        self.cv_embedding = nn.Embedding(30522, embedding_dim)  # BERT vocab size
        
        # Password Decoder (LSTM)
        self.password_decoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=True
        )
        
        # Password Output layer
        self.password_output = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, vocab_size)
        )
        
        # Password Embedding
        self.password_embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
    
    def forward(self, input_ids, attention_mask, max_password_length: int = 20):
        """Generate password from CV"""
        batch_size = input_ids.size(0)
        
        # 1. Encode CV
        cv_embeds = self.cv_embedding(input_ids)  # [batch, seq_len, emb_dim]
        
        # Apply attention mask
        cv_embeds = cv_embeds * attention_mask.unsqueeze(-1)
        
        # Transformer encoding
        cv_encoded = self.cv_encoder(cv_embeds)  # [batch, seq_len, emb_dim]
        
        # Get context vector (mean pooling)
        context_vector = torch.mean(cv_encoded, dim=1)  # [batch, emb_dim]
        
        # 2. Decode password character by character
        device = input_ids.device
        start_token = torch.zeros(batch_size, 1, dtype=torch.long).to(device)
        password_tokens = [start_token]
        
        # Initialize LSTM hidden state
        h_0 = torch.zeros(4, batch_size, 512).to(device)  # 2 layers * bidirectional
        c_0 = torch.zeros(4, batch_size, 512).to(device)
        
        for _ in range(max_password_length - 1):
            # Get last token embedding
            last_token_emb = self.password_embedding(password_tokens[-1])  # [batch, 1, emb_dim]
            
            # Add context vector
            decoder_input = last_token_emb + context_vector.unsqueeze(1)
            
            # LSTM decoding
            lstm_out, (h_0, c_0) = self.password_decoder(decoder_input, (h_0, c_0))
            
            # Predict next token
            next_token_logits = self.password_output(lstm_out)  # [batch, 1, vocab_size]
            
            # Sample next token (with temperature)
            temperature = 0.8
            probs = F.softmax(next_token_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs.squeeze(1), 1)
            
            password_tokens.append(next_token)
        
        # Concatenate all tokens
        password_tokens = torch.cat(password_tokens, dim=1)  # [batch, max_len]
        
        return password_tokens

class PasswordAttacker(nn.Module):
    """Adversarial model that tries to guess if password is deducible from CV"""
    
    def __init__(self, cv_embed_dim: int = 256, password_embed_dim: int = 128,
                 hidden_dim: int = 512):
        super().__init__()
        
        # CV Encoder
        self.cv_encoder = nn.Sequential(
            nn.Linear(cv_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Password Encoder
        self.password_encoder = nn.Sequential(
            nn.Embedding(100, password_embed_dim),
            nn.LSTM(password_embed_dim, hidden_dim // 2, 
                   batch_first=True, bidirectional=True)
        )
        
        # Joint Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),  # CV + Password features
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, cv_features, password_tokens):
        """Predict if password is deducible from CV"""
        batch_size = password_tokens.size(0)
        
        # Encode CV features
        cv_encoded = self.cv_encoder(cv_features)  # [batch, hidden_dim//2]
        
        # Encode password
        password_embeds = self.password_encoder[0](password_tokens)  # [batch, seq_len, emb_dim]
        password_lstm, _ = self.password_encoder[1](password_embeds)
        password_encoded = torch.mean(password_lstm, dim=1)  # [batch, hidden_dim]
        
        # Concatenate features
        combined = torch.cat([cv_encoded, password_encoded], dim=1)
        
        # Classify
        prediction = self.classifier(combined)
        
        return prediction

# ==============================
# 4. TRAINING FUNCTIONS
# ==============================

class AdversarialTrainer:
    """Trainer for adversarial training of password generator"""
    
    def __init__(self, generator, attacker, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.generator = generator.to(device)
        self.attacker = attacker.to(device)
        self.device = device
        
        # Optimizers
        self.gen_optimizer = torch.optim.AdamW(
            self.generator.parameters(),
            lr=1e-4,
            weight_decay=0.01
        )
        
        self.att_optimizer = torch.optim.Adam(
            self.attacker.parameters(),
            lr=1e-3,
            weight_decay=0.001
        )
        
        # Loss functions
        self.reconstruction_loss = nn.CrossEntropyLoss()
        self.adversarial_loss = nn.BCELoss()
        
        # Training stats
        self.gen_losses = []
        self.att_losses = []
        self.gen_acc = []
        self.att_acc = []
    
    def train_epoch(self, dataloader, epoch: int, 
                   lambda_adv: float = 0.5, lambda_div: float = 0.1):
        """Train for one epoch"""
        self.generator.train()
        self.attacker.train()
        
        total_gen_loss = 0
        total_att_loss = 0
        gen_correct = 0
        att_correct = 0
        total_samples = 0
        
        for batch_idx, batch in enumerate(dataloader):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            target_password = batch['password_encoded'].to(self.device)
            labels = batch['label'].to(self.device)
            
            batch_size = input_ids.size(0)
            total_samples += batch_size
            
            # ===========================================
            # 1. TRAIN ATTACKER
            # ===========================================
            self.att_optimizer.zero_grad()
            
            # Freeze generator
            for param in self.generator.parameters():
                param.requires_grad = False
            
            # Unfreeze attacker
            for param in self.attacker.parameters():
                param.requires_grad = True
            
            # Generate passwords (detached)
            with torch.no_grad():
                generated_passwords = self.generator(input_ids, attention_mask)
            
            # Get CV features (simple mean pooling)
            cv_embeds = self.generator.cv_embedding(input_ids)
            cv_features = torch.mean(cv_embeds, dim=1)
            
            # Attacker prediction
            att_predictions = self.attacker(cv_features.detach(), generated_passwords.detach())
            
            # Attacker loss (tries to predict true labels)
            att_loss = self.adversarial_loss(att_predictions.squeeze(), labels)
            
            # Backward
            att_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.attacker.parameters(), 1.0)
            self.att_optimizer.step()
            
            # Calculate attacker accuracy
            att_pred_labels = (att_predictions > 0.5).float()
            att_correct += (att_pred_labels.squeeze() == labels).sum().item()
            total_att_loss += att_loss.item()
            
            # ===========================================
            # 2. TRAIN GENERATOR
            # ===========================================
            self.gen_optimizer.zero_grad()
            
            # Freeze attacker
            for param in self.attacker.parameters():
                param.requires_grad = False
            
            # Unfreeze generator
            for param in self.generator.parameters():
                param.requires_grad = True
            
            # Generate passwords
            generated_passwords = self.generator(input_ids, attention_mask)
            
            # Generator losses
            # 2a. Reconstruction loss (against strong passwords only)
            strong_mask = (labels == 1).unsqueeze(1).expand(-1, generated_passwords.size(1))
            
            if strong_mask.any():
                # Only compute reconstruction for strong password targets
                recon_loss = self.reconstruction_loss(
                    generated_passwords[strong_mask].view(-1, 100),  # vocab_size=100
                    target_password[strong_mask].view(-1)
                )
            else:
                recon_loss = torch.tensor(0.0, device=self.device)
            
            # 2b. Adversarial loss (generator tries to fool attacker)
            att_predictions = self.attacker(cv_features, generated_passwords)
            
            # Generator wants attacker to predict 0 (not deducible)
            adv_target = torch.zeros_like(att_predictions)
            adv_loss = self.adversarial_loss(att_predictions, adv_target)
            
            # 2c. Diversity loss (encourage diverse passwords)
            unique_chars = []
            for i in range(batch_size):
                password = generated_passwords[i]
                unique_count = len(torch.unique(password))
                unique_chars.append(1.0 / (unique_count + 1e-8))
            
            div_loss = torch.mean(torch.tensor(unique_chars, device=self.device))
            
            # 2d. Total generator loss
            gen_loss = recon_loss + lambda_adv * adv_loss + lambda_div * div_loss
            
            # Backward
            gen_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), 1.0)
            self.gen_optimizer.step()
            
            total_gen_loss += gen_loss.item()
            
            # Calculate generator accuracy (on strong password generation)
            if batch_idx % 10 == 0:
                print(f"Batch {batch_idx}/{len(dataloader)}: "
                      f"Gen Loss: {gen_loss.item():.4f}, "
                      f"Att Loss: {att_loss.item():.4f}")
        
        # Calculate epoch statistics
        epoch_gen_loss = total_gen_loss / len(dataloader)
        epoch_att_loss = total_att_loss / len(dataloader)
        epoch_att_acc = att_correct / total_samples
        
        self.gen_losses.append(epoch_gen_loss)
        self.att_losses.append(epoch_att_loss)
        self.att_acc.append(epoch_att_acc)
        
        print(f"\nEpoch {epoch}:")
        print(f"  Generator Loss: {epoch_gen_loss:.4f}")
        print(f"  Attacker Loss: {epoch_att_loss:.4f}")
        print(f"  Attacker Accuracy: {epoch_att_acc:.2%}")
        
        return epoch_gen_loss, epoch_att_loss, epoch_att_acc
    
    def train(self, dataloader, num_epochs: int = 50):
        """Full training loop"""
        print(f"Starting adversarial training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        
        for epoch in range(num_epochs):
            gen_loss, att_loss, att_acc = self.train_epoch(dataloader, epoch)
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch)
        
        print("Training completed!")
        return self.gen_losses, self.att_losses, self.att_acc
    
    def save_checkpoint(self, epoch: int):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.generator.state_dict(),
            'attacker_state_dict': self.attacker.state_dict(),
            'gen_optimizer_state_dict': self.gen_optimizer.state_dict(),
            'att_optimizer_state_dict': self.att_optimizer.state_dict(),
            'gen_losses': self.gen_losses,
            'att_losses': self.att_losses,
            'att_acc': self.att_acc
        }
        
        torch.save(checkpoint, f'checkpoint_epoch_{epoch}.pt')
        print(f"Checkpoint saved for epoch {epoch}")

# ==============================
# 5. PASSWORD EVALUATION
# ==============================

class PasswordEvaluator:
    """Evaluate password strength and security"""
    
    def __init__(self):
        # Load zxcvbn if available
        try:
            from zxcvbn import zxcvbn
            self.use_zxcvbn = True
        except ImportError:
            print("zxcvbn not installed. Using simple evaluation.")
            self.use_zxcvbn = False
    
    def evaluate_password(self, password: str, cv_info: Dict = None) -> Dict:
        """Evaluate password strength"""
        results = {
            'password': password,
            'length': len(password),
            'has_upper': any(c.isupper() for c in password),
            'has_lower': any(c.islower() for c in password),
            'has_digit': any(c.isdigit() for c in password),
            'has_special': any(not c.isalnum() for c in password),
            'unique_chars': len(set(password)),
            'entropy': self._calculate_entropy(password),
            'zxcvbn_score': 0,
            'is_deducible': False
        }
        
        # Use zxcvbn if available
        if self.use_zxcvbn:
            try:
                zxcvbn_result = zxcvbn(password)
                results['zxcvbn_score'] = zxcvbn_result['score']
                results['crack_time'] = zxcvbn_result['crack_times_display']['offline_fast_hashing_1e10_per_second']
            except:
                pass
        
        # Check if password contains CV info (deducible)
        if cv_info:
            results['is_deducible'] = self._check_deducible(password, cv_info)
        
        # Overall score (0-100)
        results['overall_score'] = self._calculate_overall_score(results)
        
        return results
    
    def _calculate_entropy(self, password: str) -> float:
        """Calculate password entropy"""
        char_pool = 0
        if any(c.islower() for c in password):
            char_pool += 26
        if any(c.isupper() for c in password):
            char_pool += 26
        if any(c.isdigit() for c in password):
            char_pool += 10
        if any(not c.isalnum() for c in password):
            char_pool += 32  # Common special chars
        
        if char_pool == 0:
            return 0
        
        entropy = len(password) * (char_pool ** 0.5)
        return round(entropy, 2)
    
    def _check_deducible(self, password: str, cv_info: Dict) -> bool:
        """Check if password contains deducible information from CV"""
        password_lower = password.lower()
        
        # Check for name parts
        if cv_info['full_name']:
            name_parts = cv_info['full_name'].lower().split()
            for part in name_parts:
                if len(part) > 2 and part in password_lower:
                    return True
        
        # Check for birth year
        if cv_info['birth_year']:
            year_str = str(cv_info['birth_year'])
            if year_str in password or year_str[-2:] in password:
                return True
        
        # Check for skills
        for skill in cv_info['skills']:
            if skill.lower() in password_lower:
                return True
        
        # Check for hobbies
        for hobby in cv_info['hobbies']:
            if hobby.lower() in password_lower:
                return True
        
        return False
    
    def _calculate_overall_score(self, results: Dict) -> int:
        """Calculate overall password score (0-100)"""
        score = 0
        
        # Length (max 30 points)
        if results['length'] >= 12:
            score += 30
        elif results['length'] >= 8:
            score += 20
        elif results['length'] >= 6:
            score += 10
        
        # Character variety (max 40 points)
        variety_score = 0
        if results['has_upper']:
            variety_score += 10
        if results['has_lower']:
            variety_score += 10
        if results['has_digit']:
            variety_score += 10
        if results['has_special']:
            variety_score += 10
        score += variety_score
        
        # Entropy (max 20 points)
        if results['entropy'] > 100:
            score += 20
        elif results['entropy'] > 50:
            score += 15
        elif results['entropy'] > 25:
            score += 10
        elif results['entropy'] > 10:
            score += 5
        
        # Uniqueness (max 10 points)
        uniqueness_ratio = results['unique_chars'] / max(1, results['length'])
        if uniqueness_ratio > 0.8:
            score += 10
        elif uniqueness_ratio > 0.6:
            score += 7
        elif uniqueness_ratio > 0.4:
            score += 4
        
        return min(100, score)
    
    def generate_report(self, passwords: List[str], cv_info: Dict = None) -> pd.DataFrame:
        """Generate evaluation report for multiple passwords"""
        reports = []
        
        for password in passwords:
            eval_result = self.evaluate_password(password, cv_info)
            reports.append(eval_result)
        
        df = pd.DataFrame(reports)
        
        # Add recommendations
        df['recommendation'] = df.apply(self._get_recommendation, axis=1)
        
        return df
    
    def _get_recommendation(self, row) -> str:
        """Get recommendation based on password evaluation"""
        if row['overall_score'] >= 80:
            return "Excellent password! Keep it safe."
        elif row['overall_score'] >= 60:
            return "Good password. Consider adding more special characters."
        elif row['overall_score'] >= 40:
            return "Fair password. Try to make it longer and more complex."
        elif row['overall_score'] >= 20:
            return "Weak password. Definitely needs improvement."
        else:
            return "Very weak password. Do not use this for important accounts."

# ==============================
# 6. MAIN TRAINING SCRIPT
# ==============================

def main():
    """Main training script"""
    print("=" * 60)
    print("LLM Password Generator with Adversarial Training")
    print("=" * 60)
    
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # ===========================================
    # 1. CREATE SYNTHETIC CV DATASET
    # ===========================================
    print("\n1. Creating synthetic CV dataset...")
    
    # Sample CV data (in real scenario, load from files)
    sample_cvs = [
        {
            'raw_text': "John Smith, born in 1985. Software Engineer at Google. "
                       "Skills: Python, Java, SQL. Education: MIT 2007. "
                       "Hobbies: hiking, photography."
        },
        {
            'raw_text': "Maria Garcia, born 1990. Data Scientist at Microsoft. "
                       "Skills: Machine Learning, Python, R. Education: Stanford 2012. "
                       "Hobbies: reading, yoga."
        },
        {
            'raw_text': "David Chen, born 1988. Full Stack Developer at Amazon. "
                       "Skills: JavaScript, React, Node.js. Education: UC Berkeley 2010. "
                       "Hobbies: gaming, cooking."
        },
        {
            'raw_text': "Sarah Johnson, born 1992. Product Manager at Facebook. "
                       "Skills: Agile, Scrum, Python. Education: Harvard 2014. "
                       "Hobbies: traveling, painting."
        },
        {
            'raw_text': "Michael Brown, born 1987. DevOps Engineer at Netflix. "
                       "Skills: AWS, Docker, Kubernetes. Education: Carnegie Mellon 2009. "
                       "Hobbies: cycling, chess."
        }
    ]
    
    # Add more synthetic CVs
    for i in range(20):
        year = random.randint(1980, 1995)
        skills = random.sample(['Python', 'Java', 'SQL', 'JavaScript', 'C++', 
                               'Machine Learning', 'AWS', 'Docker', 'React', 
                               'Angular', 'Node.js'], k=3)
        hobbies = random.sample(['reading', 'writing', 'photography', 'gaming', 
                                'hiking', 'cycling', 'running', 'cooking', 'music'], k=2)
        
        cv_text = (f"Person {i+1}, born in {year}. "
                  f"Skills: {', '.join(skills)}. "
                  f"Hobbies: {', '.join(hobbies)}.")
        
        sample_cvs.append({'raw_text': cv_text})
    
    # Process CVs
    processor = CVProcessor()
    cv_data = []
    
    for cv in sample_cvs:
        cv_info = processor.parse_cv_text(cv['raw_text'])
        cv_data.append(cv_info)
    
    print(f"Processed {len(cv_data)} CVs")
    
    # ===========================================
    # 2. CREATE DATASET AND DATALOADER
    # ===========================================
    print("\n2. Creating dataset and dataloader...")
    
    # Simple tokenizer for demo
    class SimpleTokenizer:
        def __init__(self, vocab_size=10000):
            self.vocab = {str(i): i for i in range(vocab_size)}
            self.vocab_size = vocab_size
        
        def __call__(self, text, max_length=512, padding='max_length', 
                    truncation=True, return_tensors='pt'):
            # Simple character-based tokenization for demo
            tokens = [ord(c) % self.vocab_size for c in text[:max_length]]
            
            # Pad or truncate
            if len(tokens) < max_length:
                tokens = tokens + [0] * (max_length - len(tokens))
            else:
                tokens = tokens[:max_length]
            
            return {
                'input_ids': torch.tensor([tokens], dtype=torch.long),
                'attention_mask': torch.tensor([[1] * len(tokens)], dtype=torch.long)
            }
    
    tokenizer = SimpleTokenizer()
    
    # Create dataset
    dataset = CVPasswordDataset(cv_data, processor, tokenizer, max_length=128)
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0  # Set to >0 for faster loading if you have multiple cores
    )
    
    print(f"Dataloader created with batch size 4, {len(dataset)} examples")
    
    # ===========================================
    # 3. INITIALIZE MODELS
    # ===========================================
    print("\n3. Initializing models...")
    
    generator = PasswordGenerator(
        vocab_size=100,
        embedding_dim=128,  # Smaller for demo
        hidden_dim=256,
        num_layers=2
    )
    
    attacker = PasswordAttacker(
        cv_embed_dim=128,
        password_embed_dim=64,
        hidden_dim=256
    )
    
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Attacker parameters: {sum(p.numel() for p in attacker.parameters()):,}")
    
    # ===========================================
    # 4. TRAIN MODELS
    # ===========================================
    print("\n4. Starting adversarial training...")
    
    trainer = AdversarialTrainer(generator, attacker, device)
    
    # Train for fewer epochs for demo (increase for real training)
    gen_losses, att_losses, att_acc = trainer.train(dataloader, num_epochs=5)
    
    # ===========================================
    # 5. EVALUATE MODEL
    # ===========================================
    print("\n5. Evaluating trained model...")
    
    evaluator = PasswordEvaluator()
    
    # Test on sample CV
    test_cv = cv_data[0]
    print(f"\nTest CV: {test_cv['full_name']}, born {test_cv['birth_year']}")
    print(f"Skills: {', '.join(test_cv['skills'][:3])}")
    print(f"Hobbies: {', '.join(test_cv['hobbies'][:2])}")
    
    # Generate passwords
    generator.eval()
    with torch.no_grad():
        # Prepare input
        cv_text = test_cv['raw_text']
        tokens = tokenizer(cv_text, max_length=128, return_tensors='pt')
        
        input_ids = tokens['input_ids'].to(device)
        attention_mask = tokens['attention_mask'].to(device)
        
        # Generate passwords
        generated_tokens = generator(input_ids, attention_mask)
        
        # Decode passwords
        idx_to_char = {}
        chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()-_=+[]{}|;:,.<>?'
        for i, char in enumerate(chars[:90]):  # First 90 chars
            idx_to_char[i] = char
        
        passwords = []
        for i in range(min(5, generated_tokens.size(0))):
            password_chars = []
            for token in generated_tokens[i]:
                if token.item() in idx_to_char:
                    password_chars.append(idx_to_char[token.item()])
            
            password = ''.join(password_chars).replace('\x00', '')
            if password:
                passwords.append(password)
    
    print(f"\nGenerated passwords:")
    for i, pwd in enumerate(passwords[:5]):
        print(f"  {i+1}. {pwd}")
    
    # Evaluate passwords
    print(f"\nPassword evaluation:")
    report = evaluator.generate_report(passwords[:5], test_cv)
    
    for _, row in report.iterrows():
        print(f"\nPassword: {row['password']}")
        print(f"  Length: {row['length']}, Score: {row['overall_score']}/100")
        print(f"  Entropy: {row['entropy']}, Deductible: {row['is_deducible']}")
        print(f"  Recommendation: {row['recommendation']}")
    
    # ===========================================
    # 6. COMPARE WITH WEAK PASSWORDS
    # ===========================================
    print("\n" + "=" * 60)
    print("COMPARISON WITH WEAK PASSWORDS")
    print("=" * 60)
    
    weak_passwords = processor.generate_weak_passwords(test_cv)
    strong_passwords = processor.generate_strong_passwords(test_cv)
    
    print(f"\nWeak passwords from CV patterns:")
    for pwd in weak_passwords[:3]:
        eval_result = evaluator.evaluate_password(pwd, test_cv)
        print(f"  {pwd} - Score: {eval_result['overall_score']}/100, "
              f"Deductible: {eval_result['is_deducible']}")
    
    print(f"\nStrong passwords (ground truth):")
    for pwd in strong_passwords[:3]:
        eval_result = evaluator.evaluate_password(pwd, test_cv)
        print(f"  {pwd} - Score: {eval_result['overall_score']}/100, "
              f"Deductible: {eval_result['is_deducible']}")
    
    # ===========================================
    # 7. SAVE MODELS
    # ===========================================
    print("\n7. Saving models...")
    
    torch.save(generator.state_dict(), 'password_generator.pt')
    torch.save(attacker.state_dict(), 'password_attacker.pt')
    
    print("Models saved successfully!")
    
    # ===========================================
    # 8. CREATE INFERENCE API
    # ===========================================
    print("\n8. Creating inference function...")
    
    def generate_secure_password(cv_text: str, num_passwords: int = 3) -> List[Dict]:
        """Generate secure passwords from CV text"""
        # Process CV
        cv_info = processor.parse_cv_text(cv_text)
        
        # Generate passwords
        generator.eval()
        passwords = []
        
        for _ in range(num_passwords):
            with torch.no_grad():
                tokens = tokenizer(cv_text, max_length=128, return_tensors='pt')
                input_ids = tokens['input_ids'].to(device)
                attention_mask = tokens['attention_mask'].to(device)
                
                generated_tokens = generator(input_ids, attention_mask)
                
                # Decode
                password_chars = []
                for token in generated_tokens[0]:
                    if token.item() in idx_to_char:
                        password_chars.append(idx_to_char[token.item()])
                
                password = ''.join(password_chars).replace('\x00', '')
                
                if password:
                    # Evaluate
                    eval_result = evaluator.evaluate_password(password, cv_info)
                    
                    passwords.append({
                        'password': password,
                        'score': eval_result['overall_score'],
                        'length': eval_result['length'],
                        'entropy': eval_result['entropy'],
                        'is_deducible': eval_result['is_deducible'],
                        'recommendation': evaluator._get_recommendation(eval_result)
                    })
        
        return passwords
    
    # Test inference
    test_cv_text = "Alex Turner, born 1993. AI Researcher at OpenAI. Skills: Python, PyTorch, NLP. Hobbies: chess, piano."
    
    print(f"\nTesting inference with CV: {test_cv_text[:50]}...")
    
    generated = generate_secure_password(test_cv_text, num_passwords=2)
    
    for i, result in enumerate(generated):
        print(f"\nPassword {i+1}: {result['password']}")
        print(f"  Score: {result['score']}/100, Length: {result['length']}")
        print(f"  Deducible: {result['is_deducible']}")
        print(f"  Recommendation: {result['recommendation']}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)

# ==============================
# 7. UTILITY FUNCTIONS
# ==============================

def plot_training_history(gen_losses, att_losses, att_acc):
    """Plot training history"""
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(gen_losses, label='Generator Loss', marker='o')
        ax1.plot(att_losses, label='Attacker Loss', marker='s')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax2.plot(att_acc, label='Attacker Accuracy', color='green', marker='^')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Attacker Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        plt.show()
        
        print("Training history plot saved as 'training_history.png'")
    except ImportError:
        print("Matplotlib not installed. Skipping plots.")

# ==============================
# EXECUTE MAIN
# ==============================

if __name__ == "__main__":
    # Install required packages (uncomment if needed)
    # !pip install torch transformers datasets scikit-learn nltk pandas numpy
    
    main()
    
    # To plot training history, call:
    # plot_training_history(gen_losses, att_losses, att_acc)